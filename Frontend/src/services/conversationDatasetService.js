import api from './api';

export async function uploadConversationDataset(
  file,
  {
    selectedConversationColumn,
    selectedTurnColumn,
    selectedSpeakerColumn,
    selectedMessageColumn,
    selectedTimestampColumn,
  } = {}
) {
  const formData = new FormData();
  formData.append('file', file);
  if (selectedConversationColumn) formData.append('selected_conversation_column', selectedConversationColumn);
  if (selectedTurnColumn) formData.append('selected_turn_column', selectedTurnColumn);
  if (selectedSpeakerColumn) formData.append('selected_speaker_column', selectedSpeakerColumn);
  if (selectedMessageColumn) formData.append('selected_message_column', selectedMessageColumn);
  if (selectedTimestampColumn) formData.append('selected_timestamp_column', selectedTimestampColumn);

  const response = await api.post('/conversation-datasets/upload', formData, {
    headers: { 'Content-Type': 'multipart/form-data' },
  });
  return response.data;
}

export async function previewConversationDataset(datasetId, limit = 25) {
  const response = await api.get(`/conversation-datasets/${datasetId}/preview`, {
    params: { limit },
  });
  return response.data;
}

export async function configureConversationColumns(datasetId, mapping) {
  const response = await api.patch(`/conversation-datasets/${datasetId}/columns`, mapping);
  return response.data;
}

export async function deleteConversationDataset(datasetId) {
  const response = await api.delete(`/conversation-datasets/${datasetId}`);
  return response.data;
}

export async function startConversationAnalysis(datasetId, config = {}) {
  const response = await api.post(`/conversation-datasets/${datasetId}/analyze`, config);
  return response.data;
}

export async function getConversationAnalysisStatus(runId) {
  const response = await api.get(`/conversation-analysis/${runId}/status`);
  return response.data;
}

export async function retryConversationAnalysis(runId) {
  const response = await api.post(`/conversation-analysis/${runId}/retry`);
  return response.data;
}

export async function getConversationAnalysisResults(runId, params = {}) {
  const cleanParams = {};
  Object.entries(params).forEach(([k, v]) => {
    if (v !== undefined && v !== null && v !== '' && v !== 'all') {
      cleanParams[k] = v;
    }
  });
  const response = await api.get(`/conversation-analysis/${runId}/results`, {
    params: cleanParams,
  });
  return response.data;
}

export async function decideConversationSuggestion(
  suggestionId,
  {
    decision,
    selected_action = null,
    edited_value = null,
    retained_record_id = null,
    retained_row_number = null,
    confirm_destructive = false,
    notes = null,
  }
) {
  const payload = { decision, confirm_destructive, notes };
  if (selected_action) payload.selected_action = selected_action;
  if (edited_value !== null && edited_value !== undefined) payload.edited_value = edited_value;
  if (retained_record_id !== null && retained_record_id !== undefined) payload.retained_record_id = retained_record_id;
  if (retained_row_number !== null && retained_row_number !== undefined) payload.retained_row_number = retained_row_number;
  const response = await api.post(`/conversation-suggestions/${suggestionId}/decision`, payload);
  return response.data;
}

export async function bulkDecideConversationSuggestions(runId, { suggestion_ids, decision, notes = null }) {
  const response = await api.post(`/conversation-analysis/${runId}/suggestions/bulk-decision`, {
    suggestion_ids,
    decision,
    notes,
  });
  return response.data;
}

export async function applyConversationCorrections(runId) {
  const response = await api.post(`/conversation-analysis/${runId}/apply-corrections`);
  return response.data;
}

export async function undoConversationCorrections(runId, payload = {}) {
  const response = await api.post(`/conversation-analysis/${runId}/undo`, payload);
  return response.data;
}

export async function getConversationCorrectionHistory(runId) {
  const response = await api.get(`/conversation-analysis/${runId}/history`);
  return response.data;
}

export async function downloadCleanedConversationDataset(runId, exportId = null) {
  const params = exportId ? { export_id: exportId } : {};
  const response = await api.get(`/conversation-analysis/${runId}/cleaned/download`, {
    params,
    responseType: 'blob',
  });
  const disposition = response.headers?.['content-disposition'] || '';
  const match = disposition.match(/filename="?([^"]+)"?/i);
  const filename = match ? match[1] : `cleaned_conversation_${runId}.csv`;

  const url = window.URL.createObjectURL(new Blob([response.data]));
  const link = document.createElement('a');
  link.href = url;
  link.setAttribute('download', filename);
  document.body.appendChild(link);
  link.click();
  link.remove();
  window.URL.revokeObjectURL(url);
}
