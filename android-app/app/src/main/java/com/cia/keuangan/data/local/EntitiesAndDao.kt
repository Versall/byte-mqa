package com.cia.keuangan.data.local

import androidx.room.Dao
import androidx.room.Entity
import androidx.room.ForeignKey
import androidx.room.Index
import androidx.room.Insert
import androidx.room.OnConflictStrategy
import androidx.room.PrimaryKey
import androidx.room.Query
import kotlinx.coroutines.flow.Flow

object SyncStatus {
    const val PENDING_SYNC = "PENDING_SYNC"
    const val SYNCED = "SYNCED"
}

@Entity(
    tableName = "transactions",
    indices = [Index("fingerprintDuplikat"), Index("syncStatus"), Index("tanggal")]
)
data class TransactionEntity(
    @PrimaryKey val transactionId: String,
    val tanggal: String,
    val waktu: String,
    val dicatatOleh: String,
    val arusKas: String,       // EXPENSE | INCOME | TRANSFER_TOPUP
    val kategori: String,
    val merchant: String,
    val metodeBayar: String,
    val subtotal: Long,
    val diskon: Long,
    val pajakAdmin: Long,
    val totalAkhir: Long,
    val jumlahItem: Int,
    val sumberInput: String,   // PHYSICAL_RECEIPT | DIGITAL_SCREENSHOT | TEXT_INPUT | MANUAL
    val catatan: String,
    val fingerprintDuplikat: String,
    val updatedAt: String,     // ISO-8601 UTC
    val isDeleted: Boolean = false,
    val syncStatus: String = SyncStatus.PENDING_SYNC,
    val sheetRowNumber: Int? = null
)

@Entity(
    tableName = "transaction_items",
    foreignKeys = [
        ForeignKey(
            entity = TransactionEntity::class,
            parentColumns = ["transactionId"],
            childColumns = ["transactionId"],
            onDelete = ForeignKey.CASCADE
        )
    ],
    indices = [Index("transactionId")]
)
data class TransactionItemEntity(
    @PrimaryKey val itemId: String,
    val transactionId: String,
    val tanggal: String,
    val merchant: String,
    val namaItem: String,
    val qty: Double,
    val hargaSatuan: Long,
    val diskonItem: Long,
    val totalHarga: Long
)

@Entity(tableName = "merchant_rules")
data class MerchantRuleEntity(
    @PrimaryKey val ocrPattern: String,
    val cleanName: String,
    val defaultCategory: String,
    val updatedBy: String,
    val updatedAt: String,
    val syncStatus: String = SyncStatus.PENDING_SYNC
)

@Entity(tableName = "app_config")
data class AppConfigEntity(
    @PrimaryKey val key: String,
    val value: String,
    val updatedAt: String
)

@Dao
interface TransactionDao {
    @Query("SELECT * FROM transactions WHERE isDeleted = 0 ORDER BY tanggal DESC, waktu DESC, updatedAt DESC")
    fun observeActiveTransactions(): Flow<List<TransactionEntity>>

    @Query("SELECT * FROM transactions WHERE syncStatus = 'PENDING_SYNC'")
    suspend fun getPendingTransactions(): List<TransactionEntity>

    @Query("SELECT * FROM transactions WHERE transactionId = :id LIMIT 1")
    suspend fun getById(id: String): TransactionEntity?

    @Query("SELECT fingerprintDuplikat FROM transactions WHERE isDeleted = 0")
    suspend fun getAllActiveFingerprints(): List<String>

    @Query("SELECT * FROM transaction_items WHERE transactionId = :txId")
    suspend fun getItemsForTransaction(txId: String): List<TransactionItemEntity>

    @Insert(onConflict = OnConflictStrategy.REPLACE)
    suspend fun upsertTransaction(tx: TransactionEntity)

    @Insert(onConflict = OnConflictStrategy.REPLACE)
    suspend fun upsertItems(items: List<TransactionItemEntity>)

    @Query("DELETE FROM transaction_items WHERE transactionId = :txId")
    suspend fun deleteItemsForTransaction(txId: String)

    @Query("UPDATE transactions SET syncStatus = :status, sheetRowNumber = :rowNum WHERE transactionId = :txId")
    suspend fun markSynced(txId: String, status: String = SyncStatus.SYNCED, rowNum: Int?)
}

@Dao
interface MerchantRuleDao {
    @Query("SELECT * FROM merchant_rules")
    suspend fun getAllRules(): List<MerchantRuleEntity>

    @Query("SELECT * FROM merchant_rules WHERE syncStatus = 'PENDING_SYNC'")
    suspend fun getPendingRules(): List<MerchantRuleEntity>

    @Insert(onConflict = OnConflictStrategy.REPLACE)
    suspend fun upsertRule(rule: MerchantRuleEntity)

    @Query("UPDATE merchant_rules SET syncStatus = 'SYNCED' WHERE ocrPattern = :pattern")
    suspend fun markRuleSynced(pattern: String)
}

@Dao
interface AppConfigDao {
    @Query("SELECT value FROM app_config WHERE key = :key LIMIT 1")
    suspend fun getValue(key: String): String?

    @Insert(onConflict = OnConflictStrategy.REPLACE)
    suspend fun upsert(entry: AppConfigEntity)
}
