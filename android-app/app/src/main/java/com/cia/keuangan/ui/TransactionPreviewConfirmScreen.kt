package com.cia.keuangan.ui

import androidx.compose.foundation.BorderStroke
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.text.KeyboardOptions
import androidx.compose.foundation.verticalScroll
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.filled.Check
import androidx.compose.material.icons.filled.Warning
import androidx.compose.material3.Button
import androidx.compose.material3.Card
import androidx.compose.material3.CardDefaults
import androidx.compose.material3.DropdownMenuItem
import androidx.compose.material3.ExperimentalMaterial3Api
import androidx.compose.material3.ExposedDropdownMenuBox
import androidx.compose.material3.ExposedDropdownMenuDefaults
import androidx.compose.material3.Icon
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.OutlinedButton
import androidx.compose.material3.OutlinedTextField
import androidx.compose.material3.OutlinedTextFieldDefaults
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateListOf
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.text.input.KeyboardType
import androidx.compose.ui.unit.dp
import com.cia.keuangan.domain.CoupleCategory
import com.cia.keuangan.domain.LineItemDraft
import com.cia.keuangan.domain.TransactionDraft

private val AmberHighlight = Color(0xFFFFB300)
private val AmberContainer = Color(0xFFFFF8E1)

/**
 * Human-in-the-Loop Preview Confirmation Screen (Form Pratinjau UI).
 * Highlights low-confidence fields, math mismatches, and possible couple duplicates in amber
 * so the user only reviews/edits flagged fields and taps "Setuju & Simpan".
 */
@OptIn(ExperimentalMaterial3Api::class)
@Composable
fun TransactionPreviewConfirmScreen(
    draft: TransactionDraft,
    inferenceMs: Long,
    onCancel: () -> Unit,
    onConfirmSave: (TransactionDraft) -> Unit
) {
    var merchant by remember(draft.draftId) { mutableStateOf(draft.merchant.normalized) }
    var tanggal by remember(draft.draftId) { mutableStateOf(draft.tanggal.value) }
    var waktu by remember(draft.draftId) { mutableStateOf(draft.waktu.value.orEmpty()) }
    var selectedCategory by remember(draft.draftId) { mutableStateOf(draft.kategori.value) }
    var metodeBayar by remember(draft.draftId) { mutableStateOf(draft.metodeBayar.value) }
    var totalText by remember(draft.draftId) { mutableStateOf(draft.summaryAmounts.totalAkhir.value.toString()) }
    var diskonText by remember(draft.draftId) { mutableStateOf(draft.summaryAmounts.diskon.value.toString()) }
    var pajakText by remember(draft.draftId) { mutableStateOf(draft.summaryAmounts.pajakAdmin.value.toString()) }
    var catatan by remember(draft.draftId) { mutableStateOf(draft.catatan) }
    val editableItems = remember(draft.draftId) { mutableStateListOf<LineItemDraft>().apply { addAll(draft.items) } }

    var catExpanded by remember { mutableStateOf(false) }

    val warningTargets = remember(draft.validationWarnings) {
        draft.validationWarnings.map { it.targetField }.toSet()
    }

    Column(
        modifier = Modifier
            .fillMaxSize()
            .verticalScroll(rememberScrollState())
            .padding(16.dp),
        verticalArrangement = Arrangement.spacedBy(12.dp)
    ) {
        Text("Konfirmasi Pembacaan AI", style = MaterialTheme.typography.titleLarge)
        Text(
            text = "Sumber: ${draft.docType.name} | Arus Kas: ${draft.cashflowType.value.name} | Inferensi: ${inferenceMs} ms",
            style = MaterialTheme.typography.bodySmall,
            color = MaterialTheme.colorScheme.onSurfaceVariant
        )

        // Highlight Warning Banner if any low-confidence, math mismatch, or duplicate exists
        if (draft.validationWarnings.isNotEmpty()) {
            Card(
                colors = CardDefaults.cardColors(containerColor = AmberContainer),
                border = BorderStroke(1.dp, AmberHighlight),
                modifier = Modifier.fillMaxWidth()
            ) {
                Column(
                    modifier = Modifier.padding(12.dp),
                    verticalArrangement = Arrangement.spacedBy(6.dp)
                ) {
                    Row(verticalAlignment = Alignment.CenterVertically) {
                        Icon(Icons.Default.Warning, contentDescription = null, tint = AmberHighlight)
                        Spacer(Modifier.padding(4.dp))
                        Text("Perlu Diperiksa Sebelum Disimpan", style = MaterialTheme.typography.titleSmall)
                    }
                    draft.validationWarnings.forEach { w ->
                        Text("• ${w.message}", style = MaterialTheme.typography.bodySmall)
                    }
                }
            }
        }

        HighlightableTextField(
            label = "Merchant / Tujuan (${(draft.merchant.confidence * 100).toInt()}%)",
            value = merchant,
            onValueChange = { merchant = it },
            highlighted = "merchant" in warningTargets
        )

        Row(modifier = Modifier.fillMaxWidth(), horizontalArrangement = Arrangement.spacedBy(8.dp)) {
            HighlightableTextField(
                label = "Tanggal (YYYY-MM-DD)",
                value = tanggal,
                onValueChange = { tanggal = it },
                highlighted = "tanggal" in warningTargets,
                modifier = Modifier.weight(1.4f)
            )
            HighlightableTextField(
                label = "Waktu",
                value = waktu,
                onValueChange = { waktu = it },
                highlighted = false,
                modifier = Modifier.weight(1f)
            )
        }

        // Couple Category Dropdown
        ExposedDropdownMenuBox(
            expanded = catExpanded,
            onExpandedChange = { catExpanded = !catExpanded }
        ) {
            val catDisplay = runCatching { CoupleCategory.valueOf(selectedCategory).displayName }.getOrDefault(selectedCategory)
            OutlinedTextField(
                value = "$catDisplay (${draft.kategori.source})",
                onValueChange = {},
                readOnly = true,
                label = { Text("Kategori Pasangan") },
                trailingIcon = { ExposedDropdownMenuDefaults.TrailingIcon(expanded = catExpanded) },
                modifier = Modifier
                    .menuAnchor()
                    .fillMaxWidth()
            )
            ExposedDropdownMenu(expanded = catExpanded, onDismissRequest = { catExpanded = false }) {
                CoupleCategory.entries.forEach { cat ->
                    DropdownMenuItem(
                        text = { Text(cat.displayName) },
                        onClick = {
                            selectedCategory = cat.name
                            catExpanded = false
                        }
                    )
                }
            }
        }

        HighlightableTextField(
            label = "Metode Pembayaran",
            value = metodeBayar,
            onValueChange = { metodeBayar = it },
            highlighted = false
        )

        Row(modifier = Modifier.fillMaxWidth(), horizontalArrangement = Arrangement.spacedBy(8.dp)) {
            HighlightableTextField(
                label = "Diskon (Rp)",
                value = diskonText,
                onValueChange = { diskonText = it },
                highlighted = false,
                numeric = true,
                modifier = Modifier.weight(1f)
            )
            HighlightableTextField(
                label = "Pajak / Admin (Rp)",
                value = pajakText,
                onValueChange = { pajakText = it },
                highlighted = false,
                numeric = true,
                modifier = Modifier.weight(1f)
            )
        }

        HighlightableTextField(
            label = "Total Akhir (Rp) (${(draft.summaryAmounts.totalAkhir.confidence * 100).toInt()}%)",
            value = totalText,
            onValueChange = { totalText = it },
            highlighted = "summary_amounts.total_akhir" in warningTargets,
            numeric = true
        )

        if (editableItems.isNotEmpty()) {
            Text("Rincian Item (${editableItems.size})", style = MaterialTheme.typography.titleMedium)
            editableItems.forEachIndexed { idx, item ->
                val isItemWarn = item.needsReview ||
                    "items[$idx].nama_item" in warningTargets ||
                    "items[$idx].total_harga" in warningTargets
                Card(
                    colors = CardDefaults.cardColors(
                        containerColor = if (isItemWarn) AmberContainer else MaterialTheme.colorScheme.surfaceVariant
                    ),
                    border = if (isItemWarn) BorderStroke(1.dp, AmberHighlight) else null,
                    modifier = Modifier.fillMaxWidth()
                ) {
                    Column(
                        modifier = Modifier.padding(10.dp),
                        verticalArrangement = Arrangement.spacedBy(6.dp)
                    ) {
                        OutlinedTextField(
                            value = item.namaItem,
                            onValueChange = { editableItems[idx] = item.copy(namaItem = it) },
                            label = { Text("Item #${idx + 1} (${(item.confidence * 100).toInt()}%)") },
                            modifier = Modifier.fillMaxWidth()
                        )
                        Row(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                            OutlinedTextField(
                                value = item.qty.toString(),
                                onValueChange = { v ->
                                    editableItems[idx] = item.copy(qty = v.toDoubleOrNull() ?: item.qty)
                                },
                                label = { Text("Qty") },
                                keyboardOptions = KeyboardOptions(keyboardType = KeyboardType.Decimal),
                                modifier = Modifier.weight(0.8f)
                            )
                            OutlinedTextField(
                                value = item.totalHarga.toString(),
                                onValueChange = { v ->
                                    editableItems[idx] = item.copy(totalHarga = v.toLongOrNull() ?: item.totalHarga)
                                },
                                label = { Text("Total Item (Rp)") },
                                keyboardOptions = KeyboardOptions(keyboardType = KeyboardType.Number),
                                modifier = Modifier.weight(1.4f)
                            )
                        }
                    }
                }
            }
        }

        OutlinedTextField(
            value = catatan,
            onValueChange = { catatan = it },
            label = { Text("Catatan Pasangan (opsional)") },
            modifier = Modifier.fillMaxWidth()
        )

        Row(
            modifier = Modifier.fillMaxWidth(),
            horizontalArrangement = Arrangement.spacedBy(12.dp)
        ) {
            OutlinedButton(onClick = onCancel, modifier = Modifier.weight(1f)) {
                Text("Batal")
            }
            Button(
                onClick = {
                    val updated = draft.copy(
                        merchant = draft.merchant.copy(normalized = merchant.trim()),
                        tanggal = draft.tanggal.copy(value = tanggal.trim()),
                        waktu = draft.waktu.copy(value = waktu.trim().ifBlank { null }),
                        kategori = draft.kategori.copy(value = selectedCategory),
                        metodeBayar = draft.metodeBayar.copy(value = metodeBayar.trim().uppercase()),
                        summaryAmounts = draft.summaryAmounts.copy(
                            diskon = draft.summaryAmounts.diskon.copy(value = diskonText.toLongOrNull() ?: 0L),
                            pajakAdmin = draft.summaryAmounts.pajakAdmin.copy(value = pajakText.toLongOrNull() ?: 0L),
                            totalAkhir = draft.summaryAmounts.totalAkhir.copy(value = totalText.toLongOrNull() ?: 0L)
                        ),
                        items = editableItems.toList(),
                        catatan = catatan.trim()
                    )
                    onConfirmSave(updated)
                },
                modifier = Modifier.weight(1.5f)
            ) {
                Icon(Icons.Default.Check, contentDescription = null)
                Spacer(Modifier.padding(4.dp))
                Text("Setuju & Simpan")
            }
        }
    }
}

@Composable
private fun HighlightableTextField(
    label: String,
    value: String,
    onValueChange: (String) -> Unit,
    highlighted: Boolean,
    numeric: Boolean = false,
    modifier: Modifier = Modifier.fillMaxWidth()
) {
    OutlinedTextField(
        value = value,
        onValueChange = onValueChange,
        label = { Text(if (highlighted) "$label • Perlu Dicek" else label) },
        keyboardOptions = if (numeric) KeyboardOptions(keyboardType = KeyboardType.Number) else KeyboardOptions.Default,
        colors = if (highlighted) {
            OutlinedTextFieldDefaults.colors(
                focusedBorderColor = AmberHighlight,
                unfocusedBorderColor = AmberHighlight,
                focusedContainerColor = AmberContainer,
                unfocusedContainerColor = AmberContainer
            )
        } else {
            OutlinedTextFieldDefaults.colors()
        },
        modifier = modifier
    )
}
