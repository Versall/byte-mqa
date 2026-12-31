package com.cia.keuangan

import android.content.Intent
import android.net.Uri
import android.os.Build
import android.os.Bundle
import androidx.activity.ComponentActivity
import androidx.activity.compose.setContent
import androidx.compose.foundation.layout.padding
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.filled.AddCircle
import androidx.compose.material.icons.filled.List
import androidx.compose.material3.Icon
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.NavigationBar
import androidx.compose.material3.NavigationBarItem
import androidx.compose.material3.Scaffold
import androidx.compose.material3.Text
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.collectAsState
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableIntStateOf
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.rememberCoroutineScope
import androidx.compose.runtime.setValue
import androidx.compose.ui.Modifier
import com.cia.keuangan.ai.KeuanganByteMqaOnnxEngine
import com.cia.keuangan.ai.MlKitBundledOcrEngine
import com.cia.keuangan.ai.SpatialLineSorterAndByteMapper
import com.cia.keuangan.data.local.AppConfigEntity
import com.cia.keuangan.data.local.KeuanganDatabase
import com.cia.keuangan.data.local.MerchantRuleEntity
import com.cia.keuangan.data.local.SyncStatus
import com.cia.keuangan.data.local.TransactionEntity
import com.cia.keuangan.data.local.TransactionItemEntity
import com.cia.keuangan.domain.DocType
import com.cia.keuangan.domain.MerchantRule
import com.cia.keuangan.domain.TransactionDraft
import com.cia.keuangan.stage2.Stage2ValidatorAndFormatter
import com.cia.keuangan.sync.CoupleSheetsSyncWorker
import com.cia.keuangan.ui.CaptureAndQuickTextScreen
import com.cia.keuangan.ui.CoupleDashboardScreen
import com.cia.keuangan.ui.TransactionPreviewConfirmScreen
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext
import java.time.Instant
import java.util.UUID

class MainActivity : ComponentActivity() {

    private lateinit var db: KeuanganDatabase
    private lateinit var ocrEngine: MlKitBundledOcrEngine
    private var onnxEngine: KeuanganByteMqaOnnxEngine? = null
    private val stage2 = Stage2ValidatorAndFormatter()

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        db = KeuanganDatabase.getInstance(this)
        ocrEngine = MlKitBundledOcrEngine()
        onnxEngine = runCatching { KeuanganByteMqaOnnxEngine(this) }.getOrNull()

        val sharedImageUri = extractSharedImageUri(intent)
        val sharedText = extractSharedText(intent)

        setContent {
            MaterialTheme {
                val scope = rememberCoroutineScope()
                val transactions by db.transactionDao().observeActiveTransactions().collectAsState(initial = emptyList())

                var selectedTab by remember { mutableIntStateOf(0) }
                var activeDraft by remember { mutableStateOf<TransactionDraft?>(null) }
                var lastInferenceMs by remember { mutableStateOf(0L) }
                var isProcessing by remember { mutableStateOf(false) }
                var errorMessage by remember { mutableStateOf<String?>(null) }
                var spreadsheetId by remember { mutableStateOf("") }
                var partnerName by remember { mutableStateOf("Pasangan A") }

                LaunchedEffect(Unit) {
                    spreadsheetId = db.appConfigDao().getValue(CoupleSheetsSyncWorker.KEY_SPREADSHEET_ID).orEmpty()
                    partnerName = db.appConfigDao().getValue(CoupleSheetsSyncWorker.KEY_PARTNER_NAME) ?: "Pasangan A"
                }

                suspend fun runPipelineOnImage(uri: Uri) {
                    isProcessing = true
                    errorMessage = null
                    try {
                        val engine = onnxEngine
                            ?: error("File model 'keuangan_byte_mqa_int8.onnx' belum disalin ke assets/.")
                        val draftPair = withContext(Dispatchers.Default) {
                            val ocrRes = ocrEngine.extractFromUri(this@MainActivity, uri)
                            val modelInput = SpatialLineSorterAndByteMapper.encodeOcrResult(ocrRes)
                            val rawPred = engine.predict(modelInput)
                            val rules = db.merchantRuleDao().getAllRules().map {
                                MerchantRule(it.ocrPattern, it.cleanName, it.defaultCategory, it.updatedBy, it.updatedAt)
                            }
                            val fps = db.transactionDao().getAllActiveFingerprints().toSet()
                            stage2.buildTransactionDraft(modelInput, rawPred, engine.metadata, rules, fps) to rawPred.inferenceTimeMs
                        }
                        activeDraft = draftPair.first
                        lastInferenceMs = draftPair.second
                    } catch (e: Exception) {
                        errorMessage = "Gagal memproses gambar: ${e.message}"
                    } finally {
                        isProcessing = false
                    }
                }

                suspend fun runPipelineOnText(rawText: String) {
                    isProcessing = true
                    errorMessage = null
                    try {
                        val engine = onnxEngine
                            ?: error("File model 'keuangan_byte_mqa_int8.onnx' belum disalin ke assets/.")
                        val draftPair = withContext(Dispatchers.Default) {
                            val modelInput = SpatialLineSorterAndByteMapper.encodePureUserText(rawText)
                            val rawPred = engine.predict(modelInput)
                            val rules = db.merchantRuleDao().getAllRules().map {
                                MerchantRule(it.ocrPattern, it.cleanName, it.defaultCategory, it.updatedBy, it.updatedAt)
                            }
                            val fps = db.transactionDao().getAllActiveFingerprints().toSet()
                            stage2.buildTransactionDraft(modelInput, rawPred, engine.metadata, rules, fps) to rawPred.inferenceTimeMs
                        }
                        activeDraft = draftPair.first
                        lastInferenceMs = draftPair.second
                    } catch (e: Exception) {
                        errorMessage = "Gagal memproses teks: ${e.message}"
                    } finally {
                        isProcessing = false
                    }
                }

                // Auto-handle incoming Share Intent (QRIS screenshot or WhatsApp shopping list)
                LaunchedEffect(sharedImageUri, sharedText) {
                    when {
                        sharedImageUri != null -> runPipelineOnImage(sharedImageUri)
                        !sharedText.isNullOrBlank() -> runPipelineOnText(sharedText)
                    }
                }

                val currentDraft = activeDraft
                if (currentDraft != null) {
                    TransactionPreviewConfirmScreen(
                        draft = currentDraft,
                        inferenceMs = lastInferenceMs,
                        onCancel = { activeDraft = null },
                        onConfirmSave = { confirmed ->
                            scope.launch {
                                val nowUtc = Instant.now().toString()
                                val sumberInput = when (confirmed.docType) {
                                    DocType.PHYSICAL_RECEIPT -> "PHYSICAL_RECEIPT"
                                    DocType.DIGITAL_SCREENSHOT -> "DIGITAL_SCREENSHOT"
                                    DocType.USER_TEXT -> "TEXT_INPUT"
                                    DocType.MANUAL -> "MANUAL"
                                }
                                val txEntity = TransactionEntity(
                                    transactionId = confirmed.draftId,
                                    tanggal = confirmed.tanggal.value,
                                    waktu = confirmed.waktu.value.orEmpty(),
                                    dicatatOleh = partnerName,
                                    arusKas = confirmed.cashflowType.value.name,
                                    kategori = confirmed.kategori.value,
                                    merchant = confirmed.merchant.normalized,
                                    metodeBayar = confirmed.metodeBayar.value,
                                    subtotal = confirmed.summaryAmounts.subtotal.value,
                                    diskon = confirmed.summaryAmounts.diskon.value,
                                    pajakAdmin = confirmed.summaryAmounts.pajakAdmin.value,
                                    totalAkhir = confirmed.summaryAmounts.totalAkhir.value,
                                    jumlahItem = confirmed.items.size,
                                    sumberInput = sumberInput,
                                    catatan = confirmed.catatan,
                                    fingerprintDuplikat = confirmed.fingerprintDuplikat,
                                    updatedAt = nowUtc,
                                    isDeleted = false,
                                    syncStatus = SyncStatus.PENDING_SYNC
                                )
                                val itemEntities = confirmed.items.map { it ->
                                    TransactionItemEntity(
                                        itemId = UUID.randomUUID().toString(),
                                        transactionId = confirmed.draftId,
                                        tanggal = confirmed.tanggal.value,
                                        merchant = confirmed.merchant.normalized,
                                        namaItem = it.namaItem,
                                        qty = it.qty,
                                        hargaSatuan = it.hargaSatuan,
                                        diskonItem = it.diskonItem,
                                        totalHarga = it.totalHarga
                                    )
                                }
                                db.transactionDao().upsertTransaction(txEntity)
                                db.transactionDao().upsertItems(itemEntities)

                                // Learn couple merchant/category preference into Kamus_Merchant
                                val pattern = confirmed.merchant.rawOcr.ifBlank { confirmed.merchant.normalized }
                                if (pattern.isNotBlank() && confirmed.merchant.normalized.isNotBlank()) {
                                    db.merchantRuleDao().upsertRule(
                                        MerchantRuleEntity(
                                            ocrPattern = pattern,
                                            cleanName = confirmed.merchant.normalized,
                                            defaultCategory = confirmed.kategori.value,
                                            updatedBy = partnerName,
                                            updatedAt = nowUtc,
                                            syncStatus = SyncStatus.PENDING_SYNC
                                        )
                                    )
                                }

                                CoupleSheetsSyncWorker.enqueueNow(this@MainActivity)
                                activeDraft = null
                                selectedTab = 1
                            }
                        }
                    )
                } else {
                    Scaffold(
                        bottomBar = {
                            NavigationBar {
                                NavigationBarItem(
                                    selected = selectedTab == 0,
                                    onClick = { selectedTab = 0 },
                                    icon = { Icon(Icons.Default.AddCircle, contentDescription = null) },
                                    label = { Text("Catat") }
                                )
                                NavigationBarItem(
                                    selected = selectedTab == 1,
                                    onClick = { selectedTab = 1 },
                                    icon = { Icon(Icons.Default.List, contentDescription = null) },
                                    label = { Text("Riwayat") }
                                )
                            }
                        }
                    ) { innerPadding ->
                        androidx.compose.foundation.layout.Box(modifier = Modifier.padding(innerPadding)) {
                            if (selectedTab == 0) {
                                CaptureAndQuickTextScreen(
                                    isProcessing = isProcessing,
                                    errorMessage = errorMessage,
                                    onImageSelected = { uri -> scope.launch { runPipelineOnImage(uri) } },
                                    onTextSubmitted = { txt -> scope.launch { runPipelineOnText(txt) } }
                                )
                            } else {
                                CoupleDashboardScreen(
                                    transactions = transactions,
                                    currentSpreadsheetId = spreadsheetId,
                                    currentPartnerName = partnerName,
                                    onTriggerSync = { CoupleSheetsSyncWorker.enqueueNow(this@MainActivity) },
                                    onSaveSyncSettings = { newSheetId, newName ->
                                        scope.launch {
                                            val nowUtc = Instant.now().toString()
                                            db.appConfigDao().upsert(AppConfigEntity(CoupleSheetsSyncWorker.KEY_SPREADSHEET_ID, newSheetId, nowUtc))
                                            db.appConfigDao().upsert(AppConfigEntity(CoupleSheetsSyncWorker.KEY_PARTNER_NAME, newName, nowUtc))
                                            spreadsheetId = newSheetId
                                            partnerName = newName
                                            CoupleSheetsSyncWorker.enqueueNow(this@MainActivity)
                                        }
                                    }
                                )
                            }
                        }
                    }
                }
            }
        }
    }

    private fun extractSharedImageUri(intent: Intent?): Uri? {
        if (intent?.action != Intent.ACTION_SEND || intent.type?.startsWith("image/") != true) return null
        return if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.TIRAMISU) {
            intent.getParcelableExtra(Intent.EXTRA_STREAM, Uri::class.java)
        } else {
            @Suppress("DEPRECATION")
            intent.getParcelableExtra(Intent.EXTRA_STREAM)
        }
    }

    private fun extractSharedText(intent: Intent?): String? {
        if (intent?.action != Intent.ACTION_SEND || intent.type != "text/plain") return null
        return intent.getStringExtra(Intent.EXTRA_TEXT)
    }

    override fun onDestroy() {
        super.onDestroy()
        ocrEngine.close()
        onnxEngine?.close()
    }
}
