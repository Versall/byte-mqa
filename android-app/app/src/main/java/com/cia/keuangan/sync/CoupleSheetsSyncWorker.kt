package com.cia.keuangan.sync

import android.content.Context
import androidx.work.Constraints
import androidx.work.CoroutineWorker
import androidx.work.ExistingWorkPolicy
import androidx.work.NetworkType
import androidx.work.OneTimeWorkRequestBuilder
import androidx.work.WorkManager
import androidx.work.WorkerParameters
import com.cia.keuangan.data.local.KeuanganDatabase
import com.cia.keuangan.data.local.SyncStatus

/**
 * Offline-first background two-way sync worker triggered whenever network connectivity returns.
 * Pushes local PENDING_SYNC transactions & merchant rules to Google Sheets and pulls partner updates
 * using `updatedAt` last-write-wins conflict resolution.
 */
class CoupleSheetsSyncWorker(
    appContext: Context,
    params: WorkerParameters
) : CoroutineWorker(appContext, params) {

    override suspend fun doWork(): Result {
        val db = KeuanganDatabase.getInstance(applicationContext)
        val configDao = db.appConfigDao()
        val spreadsheetId = configDao.getValue(KEY_SPREADSHEET_ID)
        val oauthToken = configDao.getValue(KEY_OAUTH_TOKEN)
        if (spreadsheetId.isNullOrBlank() || oauthToken.isNullOrBlank()) {
            // Sync not linked yet; local offline Room DB continues working seamlessly.
            return Result.success()
        }

        val client = GoogleSheetsSyncClient()
        val txDao = db.transactionDao()
        val ruleDao = db.merchantRuleDao()

        return try {
            client.ensureSchemaInitialized(spreadsheetId, oauthToken)

            // 1. Push local PENDING_SYNC transactions & items
            val pendingTxs = txDao.getPendingTransactions()
            if (pendingTxs.isNotEmpty()) {
                val itemsByTx = pendingTxs.associate { tx ->
                    tx.transactionId to txDao.getItemsForTransaction(tx.transactionId)
                }
                client.appendTransactions(spreadsheetId, oauthToken, pendingTxs, itemsByTx)
                for (tx in pendingTxs) {
                    txDao.markSynced(tx.transactionId, SyncStatus.SYNCED, tx.sheetRowNumber)
                }
            }

            // 2. Push local PENDING_SYNC couple merchant rules
            val pendingRules = ruleDao.getPendingRules()
            if (pendingRules.isNotEmpty()) {
                client.appendMerchantRules(spreadsheetId, oauthToken, pendingRules)
                for (rule in pendingRules) {
                    ruleDao.markRuleSynced(rule.ocrPattern)
                }
            }

            // 3. Pull partner transactions & merchant rules (last-write-wins by ISO UTC updatedAt)
            val remoteTxs = client.pullRemoteTransactions(spreadsheetId, oauthToken)
            for (remote in remoteTxs) {
                val local = txDao.getById(remote.transactionId)
                if (local == null || (local.syncStatus == SyncStatus.SYNCED && remote.updatedAt >= local.updatedAt)) {
                    txDao.upsertTransaction(remote)
                }
            }

            val remoteRules = client.pullRemoteMerchantRules(spreadsheetId, oauthToken)
            for (r in remoteRules) {
                ruleDao.upsertRule(r)
            }

            Result.success()
        } catch (e: Exception) {
            Result.retry()
        }
    }

    companion object {
        const val KEY_SPREADSHEET_ID = "google_spreadsheet_id"
        const val KEY_OAUTH_TOKEN = "google_oauth_access_token"
        const val KEY_PARTNER_NAME = "partner_display_name"
        private const val UNIQUE_SYNC_WORK = "couple_sheets_two_way_sync"

        fun enqueueNow(context: Context) {
            val constraints = Constraints.Builder()
                .setRequiredNetworkType(NetworkType.CONNECTED)
                .build()
            val req = OneTimeWorkRequestBuilder<CoupleSheetsSyncWorker>()
                .setConstraints(constraints)
                .build()
            WorkManager.getInstance(context)
                .enqueueUniqueWork(UNIQUE_SYNC_WORK, ExistingWorkPolicy.APPEND_OR_REPLACE, req)
        }
    }
}
