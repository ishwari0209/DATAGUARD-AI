import api from './api';

export async function getAudioDatasetDetail(datasetId) {
  const response = await api.get(`/audio-datasets/${datasetId}`);
  return response.data;
}

export async function previewAudioDataset(datasetId, page = 1, pageSize = 24) {
  const response = await api.get(`/audio-datasets/${datasetId}/preview`, {
    params: { page, page_size: pageSize },
  });
  return response.data;
}

export async function configureAudioMultimodalColumns(
  datasetId,
  { selectedAudioColumn, selectedTranscriptColumn, selectedSpeakerColumn, selectedLabelColumn }
) {
  const response = await api.patch(`/audio-datasets/${datasetId}/columns`, {
    selected_audio_column: selectedAudioColumn ?? null,
    selected_transcript_column: selectedTranscriptColumn ?? '',
    selected_speaker_column: selectedSpeakerColumn ?? '',
    selected_label_column: selectedLabelColumn ?? '',
  });
  return response.data;
}

export async function startAudioAnalysis(datasetId, config = {}) {
  const response = await api.post(`/audio-datasets/${datasetId}/analyze`, config);
  return response.data;
}

export async function getAudioAnalysisStatus(runId) {
  const response = await api.get(`/audio-analysis/${runId}/status`);
  return response.data;
}

export async function getAudioAnalysisResults(runId, params = {}) {
  const cleanParams = {};
  Object.entries(params).forEach(([key, val]) => {
    if (val !== undefined && val !== null && val !== '') {
      cleanParams[key] = val;
    }
  });
  const response = await api.get(`/audio-analysis/${runId}/results`, { params: cleanParams });
  return response.data;
}

export async function decideAudioSuggestion(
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
  const response = await api.post(`/audio-suggestions/${suggestionId}/decision`, payload);
  return response.data;
}

export async function uploadReplacementAudio(suggestionId, file) {
  const formData = new FormData();
  formData.append('file', file);
  const response = await api.post(`/audio-suggestions/${suggestionId}/replace-audio`, formData, {
    headers: { 'Content-Type': 'multipart/form-data' },
  });
  return response.data;
}

export async function bulkDecideAudioSuggestions(runId, { suggestion_ids, decision, notes = null }) {
  const response = await api.post(`/audio-analysis/${runId}/suggestions/bulk-decision`, {
    suggestion_ids,
    decision,
    notes,
  });
  return response.data;
}

export async function applyAudioCorrections(runId) {
  const response = await api.post(`/audio-analysis/${runId}/apply-corrections`);
  return response.data;
}

export async function undoAudioCorrections(runId, payload = {}) {
  const response = await api.post(`/audio-analysis/${runId}/undo`, payload);
  return response.data;
}

export async function getAudioCorrectionHistory(runId) {
  const response = await api.get(`/audio-analysis/${runId}/history`);
  return response.data;
}

export async function deleteAudioDataset(datasetId) {
  const response = await api.delete(`/audio-datasets/${datasetId}`);
  return response.data;
}

function _triggerBlobDownload(blobData, filename) {
  const blobUrl = window.URL.createObjectURL(new Blob([blobData]));
  const link = document.createElement('a');
  link.href = blobUrl;
  link.setAttribute('download', filename);
  document.body.appendChild(link);
  link.click();
  link.remove();
  window.URL.revokeObjectURL(blobUrl);
}

export async function downloadCleanedAudioDataset(
  runId,
  filename = 'cleaned_audio_dataset.zip',
  exportId = null
) {
  const params = exportId ? { export_id: exportId } : {};
  const response = await api.get(`/audio-analysis/${runId}/cleaned/download`, {
    params,
    responseType: 'blob',
  });
  _triggerBlobDownload(response.data, filename);
}

export async function downloadAudioQualityReport(runId, format = 'json') {
  const ext = format === 'csv' ? 'csv' : 'json';
  const response = await api.get(`/audio-analysis/${runId}/report/download`, {
    params: { format: ext },
    responseType: 'blob',
  });
  _triggerBlobDownload(response.data, `audio_quality_report_run_${runId}.${ext}`);
}

export async function fetchAuthorizedAudioBlobUrl(datasetId, recordId) {
  const response = await api.get(`/audio-datasets/${datasetId}/records/${encodeURIComponent(recordId)}/audio`, {
    responseType: 'blob',
  });
  return window.URL.createObjectURL(response.data);
}

export async function fetchAuthorizedAudioPathBlobUrl(apiPath) {
  const normalized = apiPath.startsWith('/api/') ? apiPath.slice(4) : apiPath;
  const response = await api.get(normalized, {
    responseType: 'blob',
  });
  return window.URL.createObjectURL(response.data);
}
