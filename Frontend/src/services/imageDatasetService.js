import api from './api';

export async function getImageDatasetDetail(datasetId) {
  const response = await api.get(`/image-datasets/${datasetId}`);
  return response.data;
}

export async function previewImageDataset(datasetId, page = 1, pageSize = 24) {
  const response = await api.get(`/image-datasets/${datasetId}/preview`, {
    params: { page, page_size: pageSize },
  });
  return response.data;
}

export async function configureMultimodalColumns(
  datasetId,
  { selectedImageColumn, selectedTextColumn, selectedLabelColumn }
) {
  const response = await api.patch(`/image-datasets/${datasetId}/columns`, {
    selected_image_column: selectedImageColumn ?? null,
    selected_text_column: selectedTextColumn ?? '',
    selected_label_column: selectedLabelColumn ?? '',
  });
  return response.data;
}

export async function startImageAnalysis(datasetId, config = {}) {
  const response = await api.post(`/image-datasets/${datasetId}/analyze`, config);
  return response.data;
}

export async function getImageAnalysisStatus(runId) {
  const response = await api.get(`/image-analysis/${runId}/status`);
  return response.data;
}

export async function getImageAnalysisResults(runId, params = {}) {
  const cleanParams = {};
  Object.entries(params).forEach(([key, val]) => {
    if (val !== undefined && val !== null && val !== '') {
      cleanParams[key] = val;
    }
  });
  const response = await api.get(`/image-analysis/${runId}/results`, { params: cleanParams });
  return response.data;
}

export async function decideImageSuggestion(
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
  const response = await api.post(`/image-suggestions/${suggestionId}/decision`, payload);
  return response.data;
}

export async function uploadReplacementImage(suggestionId, file) {
  const formData = new FormData();
  formData.append('file', file);
  const response = await api.post(`/image-suggestions/${suggestionId}/replace-image`, formData, {
    headers: { 'Content-Type': 'multipart/form-data' },
  });
  return response.data;
}

export async function bulkDecideImageSuggestions(runId, { suggestion_ids, decision, notes = null }) {
  const response = await api.post(`/image-analysis/${runId}/suggestions/bulk-decision`, {
    suggestion_ids,
    decision,
    notes,
  });
  return response.data;
}

export async function applyImageCorrections(runId) {
  const response = await api.post(`/image-analysis/${runId}/apply-corrections`);
  return response.data;
}

export async function undoImageCorrections(runId, payload = {}) {
  const response = await api.post(`/image-analysis/${runId}/undo`, payload);
  return response.data;
}

export async function getImageCorrectionHistory(runId) {
  const response = await api.get(`/image-analysis/${runId}/history`);
  return response.data;
}

export async function deleteImageDataset(datasetId) {
  const response = await api.delete(`/image-datasets/${datasetId}`);
  return response.data;
}

export async function downloadCleanedImageDataset(runId, filename = 'cleaned_image_dataset.zip', exportId = null) {
  const params = exportId ? { export_id: exportId } : {};
  const response = await api.get(`/image-analysis/${runId}/cleaned/download`, {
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

export async function fetchAuthorizedThumbnailBlobUrl(apiPath) {
  if (!apiPath) return null;
  const rel = apiPath.startsWith('/api/') ? apiPath.slice(4) : apiPath;
  const response = await api.get(rel, { responseType: 'blob' });
  return window.URL.createObjectURL(response.data);
}

export function getCleanedRecordImageUrl(runId, recordId, exportId = null) {
  if (!runId || !recordId) return null;
  const base = `/api/image-analysis/${runId}/cleaned/records/${encodeURIComponent(recordId)}/image`;
  return exportId ? `${base}?export_id=${encodeURIComponent(exportId)}` : base;
}
