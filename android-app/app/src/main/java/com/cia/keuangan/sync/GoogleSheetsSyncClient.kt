package com.cia.keuangan.sync

import com.cia.keuangan.data.local.MerchantRuleEntity
import com.cia.keuangan.data.local.SyncStatus
import com.cia.keuangan.data.local.TransactionEntity
import com.cia.keuangan.data.local.TransactionItemEntity
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.withContext
import kotlinx.serialization.json.Json
import kotlinx.serialization.json.JsonArray
import kotlinx.serialization.json.JsonPrimitive
import kotlinx.serialization.json.buildJsonArray
import kotlinx.serialization.json.buildJsonObject
import kotlinx.serialization.json.jsonArray
import kotlinx.serialization.json.jsonObject
import kotlinx.serialization.json.jsonPrimitive
import kotlinx.serialization.json.put
import okhttp3.MediaType.Companion.toMediaType
import okhttp3.OkHttpClient
import okhttp3.Request
import okhttp3.RequestBody.Companion.toRequestBody
import java.io.IOException

/**
 * Zero-Server Couple Sync via Google Sheets REST API v4 across 4 canonical tabs:
 *   1. `Transaksi`      (18 columns)
 *   2. `Detail_Item`    (9 columns)
 *   3. `Kamus_Merchant` (5 columns)
 *   4. `Konfigurasi`    (3 columns)
 */
class GoogleSheetsSyncClient(
    private val http: OkHttpClient = OkHttpClient(),
    private val json: Json = Json { ignoreUnknownKeys = true }
) {
    private val jsonMediaType = "application/json; charset=utf-8".toMediaType()

    companion object {
        const val TAB_TRANSAKSI = "Transaksi"
        const val TAB_DETAIL_ITEM = "Detail_Item"
        const val TAB_KAMUS_MERCHANT = "Kamus_Merchant"
        const val TAB_KONFIGURASI = "Konfigurasi"

        val HEADERS_TRANSAKSI = listOf(
            "transaction_id", "tanggal", "waktu", "dicatat_oleh", "arus_kas", "kategori",
            "merchant", "metode_bayar", "subtotal", "diskon", "pajak_admin", "total_akhir",
            "jumlah_item", "sumber_input", "catatan", "fingerprint_duplikat", "updated_at", "is_deleted"
        )
        val HEADERS_DETAIL_ITEM = listOf(
            "item_id", "transaction_id", "tanggal", "merchant", "nama_item",
            "qty", "harga_satuan", "diskon_item", "total_harga"
        )
        val HEADERS_KAMUS_MERCHANT = listOf(
            "pola_ocr_merchant", "nama_merchant_bersih", "kategori_default", "updated_by", "updated_at"
        )
        val HEADERS_KONFIGURASI = listOf("key", "value", "updated_at")
    }

    /** Ensure the 4 required tabs & header rows exist in the shared couple Google Spreadsheet. */
    suspend fun ensureSchemaInitialized(spreadsheetId: String, oauthToken: String) = withContext(Dispatchers.IO) {
        val metaUrl = "https://sheets.googleapis.com/v4/spreadsheets/$spreadsheetId?fields=sheets.properties.title"
        val existingTitles = mutableSetOf<String>()
        executeGet(metaUrl, oauthToken)?.let { body ->
            val root = json.parseToJsonElement(body).jsonObject
            root["sheets"]?.jsonArray?.forEach { el ->
                el.jsonObject["properties"]?.jsonObject?.get("title")?.jsonPrimitive?.content?.let {
                    existingTitles.add(it)
                }
            }
        }

        val required = listOf(
            TAB_TRANSAKSI to HEADERS_TRANSAKSI,
            TAB_DETAIL_ITEM to HEADERS_DETAIL_ITEM,
            TAB_KAMUS_MERCHANT to HEADERS_KAMUS_MERCHANT,
            TAB_KONFIGURASI to HEADERS_KONFIGURASI
        )
        val missingTabs = required.filter { it.first !in existingTitles }
        if (missingTabs.isNotEmpty()) {
            val batchBody = buildJsonObject {
                put("requests", buildJsonArray {
                    for ((title, _) in missingTabs) {
                        add(buildJsonObject {
                            put("addSheet", buildJsonObject {
                                put("properties", buildJsonObject { put("title", title) })
                            })
                        })
                    }
                })
            }
            executePost("https://sheets.googleapis.com/v4/spreadsheets/$spreadsheetId:batchUpdate", oauthToken, batchBody.toString())
            for ((title, headers) in missingTabs) {
                appendRows(spreadsheetId, oauthToken, "$title!A1", listOf(headers))
            }
        }
    }

    suspend fun appendTransactions(
        spreadsheetId: String,
        oauthToken: String,
        transactions: List<TransactionEntity>,
        itemsByTx: Map<String, List<TransactionItemEntity>>
    ) = withContext(Dispatchers.IO) {
        if (transactions.isEmpty()) return@withContext
        val txRows = transactions.map { tx ->
            listOf(
                tx.transactionId, tx.tanggal, tx.waktu, tx.dicatatOleh, tx.arusKas, tx.kategori,
                tx.merchant, tx.metodeBayar, tx.subtotal.toString(), tx.diskon.toString(),
                tx.pajakAdmin.toString(), tx.totalAkhir.toString(), tx.jumlahItem.toString(),
                tx.sumberInput, tx.catatan, tx.fingerprintDuplikat, tx.updatedAt, tx.isDeleted.toString()
            )
        }
        appendRows(spreadsheetId, oauthToken, "$TAB_TRANSAKSI!A:R", txRows)

        val allItemRows = transactions.flatMap { tx ->
            itemsByTx[tx.transactionId].orEmpty().map { it ->
                listOf(
                    it.itemId, it.transactionId, it.tanggal, it.merchant, it.namaItem,
                    it.qty.toString(), it.hargaSatuan.toString(), it.diskonItem.toString(), it.totalHarga.toString()
                )
            }
        }
        if (allItemRows.isNotEmpty()) {
            appendRows(spreadsheetId, oauthToken, "$TAB_DETAIL_ITEM!A:I", allItemRows)
        }
    }

    suspend fun appendMerchantRules(
        spreadsheetId: String,
        oauthToken: String,
        rules: List<MerchantRuleEntity>
    ) = withContext(Dispatchers.IO) {
        if (rules.isEmpty()) return@withContext
        val rows = rules.map { r ->
            listOf(r.ocrPattern, r.cleanName, r.defaultCategory, r.updatedBy, r.updatedAt)
        }
        appendRows(spreadsheetId, oauthToken, "$TAB_KAMUS_MERCHANT!A:E", rows)
    }

    suspend fun pullRemoteTransactions(spreadsheetId: String, oauthToken: String): List<TransactionEntity> =
        withContext(Dispatchers.IO) {
            val url = "https://sheets.googleapis.com/v4/spreadsheets/$spreadsheetId/values/$TAB_TRANSAKSI!A2:R"
            val body = executeGet(url, oauthToken) ?: return@withContext emptyList()
            val values = json.parseToJsonElement(body).jsonObject["values"]?.jsonArray ?: return@withContext emptyList()

            values.mapIndexedNotNull { idx, rowEl ->
                val cols = rowEl.jsonArray.map { it.jsonPrimitive.content }
                if (cols.size < 12) return@mapIndexedNotNull null
                TransactionEntity(
                    transactionId = cols[0],
                    tanggal = cols.getOrElse(1) { "" },
                    waktu = cols.getOrElse(2) { "" },
                    dicatatOleh = cols.getOrElse(3) { "Pasangan" },
                    arusKas = cols.getOrElse(4) { "EXPENSE" },
                    kategori = cols.getOrElse(5) { "MAKAN_JAJAN" },
                    merchant = cols.getOrElse(6) { "" },
                    metodeBayar = cols.getOrElse(7) { "LAINNYA" },
                    subtotal = cols.getOrElse(8) { "0" }.toLongOrNull() ?: 0L,
                    diskon = cols.getOrElse(9) { "0" }.toLongOrNull() ?: 0L,
                    pajakAdmin = cols.getOrElse(10) { "0" }.toLongOrNull() ?: 0L,
                    totalAkhir = cols.getOrElse(11) { "0" }.toLongOrNull() ?: 0L,
                    jumlahItem = cols.getOrElse(12) { "0" }.toIntOrNull() ?: 0,
                    sumberInput = cols.getOrElse(13) { "MANUAL" },
                    catatan = cols.getOrElse(14) { "" },
                    fingerprintDuplikat = cols.getOrElse(15) { "" },
                    updatedAt = cols.getOrElse(16) { "" },
                    isDeleted = cols.getOrElse(17) { "false" }.equals("true", ignoreCase = true),
                    syncStatus = SyncStatus.SYNCED,
                    sheetRowNumber = idx + 2
                )
            }
        }

    suspend fun pullRemoteMerchantRules(spreadsheetId: String, oauthToken: String): List<MerchantRuleEntity> =
        withContext(Dispatchers.IO) {
            val url = "https://sheets.googleapis.com/v4/spreadsheets/$spreadsheetId/values/$TAB_KAMUS_MERCHANT!A2:E"
            val body = executeGet(url, oauthToken) ?: return@withContext emptyList()
            val values = json.parseToJsonElement(body).jsonObject["values"]?.jsonArray ?: return@withContext emptyList()
            values.mapNotNull { rowEl ->
                val cols = rowEl.jsonArray.map { it.jsonPrimitive.content }
                if (cols.size < 3) return@mapNotNull null
                MerchantRuleEntity(
                    ocrPattern = cols[0],
                    cleanName = cols[1],
                    defaultCategory = cols[2],
                    updatedBy = cols.getOrElse(3) { "Pasangan" },
                    updatedAt = cols.getOrElse(4) { "" },
                    syncStatus = SyncStatus.SYNCED
                )
            }
        }

    private fun appendRows(spreadsheetId: String, oauthToken: String, range: String, rows: List<List<String>>) {
        val url = "https://sheets.googleapis.com/v4/spreadsheets/$spreadsheetId/values/$range:append?valueInputOption=USER_ENTERED&insertDataOption=INSERT_ROWS"
        val payload = buildJsonObject {
            put("values", JsonArray(rows.map { r -> JsonArray(r.map { JsonPrimitive(it) }) }))
        }
        executePost(url, oauthToken, payload.toString())
    }

    private fun executeGet(url: String, oauthToken: String): String? {
        val req = Request.Builder()
            .url(url)
            .header("Authorization", "Bearer $oauthToken")
            .get()
            .build()
        http.newCall(req).execute().use { resp ->
            if (!resp.isSuccessful) throw IOException("Sheets GET failed (${resp.code}): ${resp.message}")
            return resp.body?.string()
        }
    }

    private fun executePost(url: String, oauthToken: String, jsonBody: String): String? {
        val req = Request.Builder()
            .url(url)
            .header("Authorization", "Bearer $oauthToken")
            .post(jsonBody.toRequestBody(jsonMediaType))
            .build()
        http.newCall(req).execute().use { resp ->
            if (!resp.isSuccessful) throw IOException("Sheets POST failed (${resp.code}): ${resp.message}")
            return resp.body?.string()
        }
    }
}
