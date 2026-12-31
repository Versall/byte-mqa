package com.cia.keuangan.ui

import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.lazy.LazyColumn
import androidx.compose.foundation.lazy.items
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.filled.CloudDone
import androidx.compose.material.icons.filled.CloudQueue
import androidx.compose.material.icons.filled.Sync
import androidx.compose.material3.AlertDialog
import androidx.compose.material3.Button
import androidx.compose.material3.Card
import androidx.compose.material3.FilterChip
import androidx.compose.material3.Icon
import androidx.compose.material3.IconButton
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.OutlinedTextField
import androidx.compose.material3.Text
import androidx.compose.material3.TextButton
import androidx.compose.runtime.Composable
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.unit.dp
import com.cia.keuangan.data.local.SyncStatus
import com.cia.keuangan.data.local.TransactionEntity
import java.text.NumberFormat
import java.util.Locale

/**
 * Shared Couple Ledger Dashboard displaying local Room transactions synced with Google Sheets.
 */
@Composable
fun CoupleDashboardScreen(
    transactions: List<TransactionEntity>,
    currentSpreadsheetId: String,
    currentPartnerName: String,
    onTriggerSync: () -> Unit,
    onSaveSyncSettings: (spreadsheetId: String, partnerName: String) -> Unit
) {
    var partnerFilter by remember { mutableStateOf("SEMUA") }
    var showSettings by remember { mutableStateOf(false) }

    val idrFmt = remember { NumberFormat.getCurrencyInstance(Locale("id", "ID")).apply { maximumFractionDigits = 0 } }
    val filtered = remember(transactions, partnerFilter) {
        if (partnerFilter == "SEMUA") transactions else transactions.filter { it.dicatatOleh == partnerFilter }
    }
    val totalExpense = filtered.filter { it.arusKas == "EXPENSE" }.sumOf { it.totalAkhir }
    val totalIncome = filtered.filter { it.arusKas == "INCOME" }.sumOf { it.totalAkhir }
    val pendingCount = transactions.count { it.syncStatus == SyncStatus.PENDING_SYNC }

    Column(
        modifier = Modifier
            .fillMaxSize()
            .padding(16.dp),
        verticalArrangement = Arrangement.spacedBy(12.dp)
    ) {
        Row(
            modifier = Modifier.fillMaxWidth(),
            horizontalArrangement = Arrangement.SpaceBetween,
            verticalAlignment = Alignment.CenterVertically
        ) {
            Column {
                Text("Keuangan Pasangan", style = MaterialTheme.typography.titleLarge)
                Text(
                    text = if (pendingCount > 0) "$pendingCount menunggu sinkronisasi Sheets" else "Tersinkronisasi",
                    style = MaterialTheme.typography.bodySmall,
                    color = MaterialTheme.colorScheme.onSurfaceVariant
                )
            }
            Row {
                TextButton(onClick = { showSettings = true }) { Text("Sheet") }
                IconButton(onClick = onTriggerSync) {
                    Icon(Icons.Default.Sync, contentDescription = "Sinkronkan Sekarang")
                }
            }
        }

        Card(modifier = Modifier.fillMaxWidth()) {
            Row(
                modifier = Modifier
                    .fillMaxWidth()
                    .padding(16.dp),
                horizontalArrangement = Arrangement.SpaceBetween
            ) {
                Column {
                    Text("Pengeluaran", style = MaterialTheme.typography.labelMedium)
                    Text(idrFmt.format(totalExpense), style = MaterialTheme.typography.titleMedium, color = MaterialTheme.colorScheme.error)
                }
                Column(horizontalAlignment = Alignment.End) {
                    Text("Pemasukan", style = MaterialTheme.typography.labelMedium)
                    Text(idrFmt.format(totalIncome), style = MaterialTheme.typography.titleMedium, color = MaterialTheme.colorScheme.primary)
                }
            }
        }

        Row(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
            val partners = (listOf("SEMUA", currentPartnerName) + transactions.map { it.dicatatOleh }).distinct()
            partners.take(4).forEach { p ->
                FilterChip(
                    selected = partnerFilter == p,
                    onClick = { partnerFilter = p },
                    label = { Text(p) }
                )
            }
        }

        LazyColumn(verticalArrangement = Arrangement.spacedBy(8.dp)) {
            items(filtered, key = { it.transactionId }) { tx ->
                Card(modifier = Modifier.fillMaxWidth()) {
                    Row(
                        modifier = Modifier
                            .fillMaxWidth()
                            .padding(12.dp),
                        horizontalArrangement = Arrangement.SpaceBetween,
                        verticalAlignment = Alignment.CenterVertically
                    ) {
                        Column(modifier = Modifier.weight(1f)) {
                            Text(tx.merchant.ifBlank { "(Tanpa Merchant)" }, style = MaterialTheme.typography.titleSmall)
                            Text(
                                "${tx.tanggal} • ${tx.kategori} • ${tx.dicatatOleh} (${tx.metodeBayar})",
                                style = MaterialTheme.typography.bodySmall,
                                color = MaterialTheme.colorScheme.onSurfaceVariant
                            )
                        }
                        Column(horizontalAlignment = Alignment.End) {
                            Text(
                                text = (if (tx.arusKas == "INCOME") "+" else "-") + idrFmt.format(tx.totalAkhir),
                                style = MaterialTheme.typography.titleSmall
                            )
                            Icon(
                                imageVector = if (tx.syncStatus == SyncStatus.SYNCED) Icons.Default.CloudDone else Icons.Default.CloudQueue,
                                contentDescription = tx.syncStatus,
                                tint = MaterialTheme.colorScheme.onSurfaceVariant
                            )
                        }
                    }
                }
            }
        }
    }

    if (showSettings) {
        var sheetInput by remember { mutableStateOf(currentSpreadsheetId) }
        var nameInput by remember { mutableStateOf(currentPartnerName) }
        AlertDialog(
            onDismissRequest = { showSettings = false },
            title = { Text("Pengaturan Google Sheets Pasangan") },
            text = {
                Column(verticalArrangement = Arrangement.spacedBy(10.dp)) {
                    OutlinedTextField(
                        value = nameInput,
                        onValueChange = { nameInput = it },
                        label = { Text("Nama Profil Anda (mis. Suami / Istri)") }
                    )
                    OutlinedTextField(
                        value = sheetInput,
                        onValueChange = { sheetInput = it },
                        label = { Text("Google Spreadsheet ID Bersama") }
                    )
                }
            },
            confirmButton = {
                Button(onClick = {
                    onSaveSyncSettings(sheetInput.trim(), nameInput.trim().ifBlank { "Pasangan A" })
                    showSettings = false
                }) { Text("Simpan") }
            },
            dismissButton = {
                TextButton(onClick = { showSettings = false }) { Text("Tutup") }
            }
        )
    }
}
