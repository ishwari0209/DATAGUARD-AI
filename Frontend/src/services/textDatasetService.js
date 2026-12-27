import api from './api';

const inFlightTextRequests = new Map();

function deduplicateTextRequest(key, fn) {
  if (inFlightTextRequests.has(key)) {
    return inFlightTextRequests.get(key);
  }
  const promise = Promise.resolve()
    .then(fn)
    .finally(() => {
      inFlightTextRequests.delete(key);
    });
  inFlightTextRequests.set(key, promise);
  return promise;
}

export async function uploadTextDataset(file, { selectedTextColumn, selectedLabelColumn, onUploadProgress } = {}) {
  const formData = new FormData();
  formData.append('file', file);
  if (selectedTextColumn) {
    formData.append('selected_text_column', selectedTextColumn);
  }
  if (selectedLabelColumn) {
    formData.append('selected_label_column', selectedLabelColumn);
  }

  const response = await api.post('/text-datasets/upload', formData, {
    headers: { 'Content-Type': 'multipart/form-data' },
    onUploadProgress: (event) => {
      if (onUploadProgress && event.total) {
        const pct = Math.min(100, Math.round((event.loaded * 100) / event.total));
        onUploadProgress(pct);
      }
    },
  });
  return response.data;
}

export async function listTextDatasets() {
  const response = await api.get('/text-datasets');
  return response.data;
}

export async function previewTextDataset(datasetId, limit = 20) {
  const response = await api.get(`/text-datasets/${datasetId}/preview`, {
    params: { limit },
  });
  return response.data;
}

export async function preprocessTextDataset(datasetId, config = null) {
  const response = await api.post(`/text-datasets/${datasetId}/preprocess`, config);
  return response.data;
}

export async function configureTextDatasetColumns(datasetId, { selectedTextColumn, selectedLabelColumn }) {
  const response = await api.patch(`/text-datasets/${datasetId}/columns`, {
    selected_text_column: selectedTextColumn || null,
    selected_label_column: selectedLabelColumn || '',
  });
  return response.data;
}

export async function startTextAnalysis(datasetId, config = {}) {
  const response = await api.post(`/text-datasets/${datasetId}/analyze`, config);
  return response.data;
}

export async function getTextAnalysisStatus(runId) {
  const response = await api.get(`/text-analysis/${runId}/status`);
  return response.data;
}

export async function getTextAnalysisResults(runId, params = {}) {
  const cleanParams = {};
  Object.entries(params).forEach(([key, val]) => {
    if (val !== undefined && val !== null && val !== '') {
      cleanParams[key] = val;
    }
  });
  const response = await api.get(`/text-analysis/${runId}/results`, {
    params: cleanParams,
  });
  return response.data;
}

export async function getTextIssueDetail(runId, issueId) {
  const response = await api.get(`/text-analysis/${runId}/issues/${issueId}`);
  return response.data;
}

export async function deleteTextDataset(datasetId) {
  const response = await api.delete(`/text-datasets/${datasetId}`);
  return response.data;
}

export async function getTextCorrectionSuggestions(runId, params = {}) {
  const cleanParams = {};
  Object.entries(params).forEach(([k, v]) => {
    if (v !== undefined && v !== null && v !== '' && v !== 'all') {
      cleanParams[k] = v;
    }
  });
  const response = await api.get(`/text-analysis/${runId}/suggestions`, { params: cleanParams });
  return response.data;
}

export async function decideTextSuggestion(
  suggestionId,
  {
    decision,
    edited_text = null,
    selected_action = null,
    retained_record_id = null,
    retained_row_number = null,
    confirm_destructive = false,
    notes = null,
  }
) {
  const payload = { decision, confirm_destructive, notes };
  if (edited_text !== null && edited_text !== undefined) {
    payload.edited_text = edited_text;
  }
  if (selected_action !== null && selected_action !== undefined) {
    payload.selected_action = selected_action;
  }
  if (retained_record_id !== null && retained_record_id !== undefined) {
    payload.retained_record_id = retained_record_id;
  }
  if (retained_row_number !== null && retained_row_number !== undefined) {
    payload.retained_row_number = retained_row_number;
  }
  const response = await api.post(`/text-suggestions/${suggestionId}/decision`, payload);
  return response.data;
}

export async function bulkDecideTextSuggestions(runId, { suggestion_ids, decision, notes = null }) {
  const response = await api.post(`/text-analysis/${runId}/suggestions/bulk-decision`, {
    suggestion_ids,
    decision,
    notes,
  });
  return response.data;
}

export async function applyTextCorrections(runId) {
  return deduplicateTextRequest(`apply-text-corrections:${runId}`, async () => {
    const response = await api.post(`/text-analysis/${runId}/apply-corrections`);
    return response.data;
  });
}

export async function undoTextCorrections(runId, payload = {}) {
  const response = await api.post(`/text-analysis/${runId}/undo`, payload);
  return response.data;
}

export async function getTextCorrectionHistory(runId) {
  const response = await api.get(`/text-analysis/${runId}/history`);
  return response.data;
}

export async function downloadCleanedTextDataset(runId, filename = 'cleaned_text_dataset', exportId = null) {
  const params = exportId ? { export_id: exportId } : {};
  const response = await api.get(`/text-analysis/${runId}/cleaned/download`, {
    params,
    responseType: 'blob',
  });
  const blobUrl = window.URL.createObjectURL(new Blob([response.data]));
  const link = document.createElement('a');
  link.href = blobUrl;
  link.setAttribute('download', filename);
  document.body.appendChild(link);
  link.click();
  link.remove();
  window.URL.revokeObjectURL(blobUrl);
}
