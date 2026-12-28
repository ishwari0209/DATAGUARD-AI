import api from './api';

const inFlightRequests = new Map();

function deduplicateRequest(key, fn) {
  if (inFlightRequests.has(key)) {
    return inFlightRequests.get(key);
  }
  const promise = Promise.resolve()
    .then(fn)
    .finally(() => {
      inFlightRequests.delete(key);
    });
  inFlightRequests.set(key, promise);
  return promise;
}

export async function startDatasetAnalysis(datasetId, duplicateColumns = null) {
  return deduplicateRequest(`start-analysis:${datasetId}`, async () => {
    const payload = duplicateColumns?.length ? { duplicate_columns: duplicateColumns } : {};
    const response = await api.post(`/datasets/${datasetId}/analyze`, payload);
    return response.data;
  });
}

export async function listDatasetAnalyses(datasetId) {
  const response = await api.get(`/datasets/${datasetId}/analyses`);
  return response.data;
}

export async function listAllAnalyses() {
  const response = await api.get('/analysis');
  return response.data;
}

export async function getAnalysisStatus(runId) {
  const response = await api.get(`/analysis/${runId}/status`);
  return response.data;
}

export async function getAnalysisResults(runId) {
  const response = await api.get(`/analysis/${runId}/results`);
  return response.data;
}

export async function getAgentFindings(runId, { agent_name, severity } = {}) {
  const params = {};
  if (agent_name && agent_name !== 'all') params.agent_name = agent_name;
  if (severity && severity !== 'all') params.severity = severity;
  const response = await api.get(`/analysis/${runId}/findings`, { params });
  return response.data;
}

export async function getCorrectionSuggestions(
  runId,
  { status, category, severity, columnName, agentSource } = {}
) {
  const params = {};
  if (status && status !== 'all') params.status = status;
  if (category && category !== 'all') params.category = category;
  if (severity && severity !== 'all') params.severity = severity;
  if (columnName && columnName !== 'all') params.column_name = columnName;
  if (agentSource && agentSource !== 'all') params.agent_source = agentSource;
  const response = await api.get(`/analysis/${runId}/suggestions`, { params });
  return response.data;
}

export async function decideCorrectionSuggestion(suggestionId, decision, notes = null) {
  const response = await api.post(`/suggestions/${suggestionId}/decision`, {
    decision,
    notes,
  });
  return response.data;
}

export async function bulkDecideSuggestions(runId, suggestionIds, decision, notes = null) {
  const response = await api.post(`/analysis/${runId}/suggestions/bulk-decision`, {
    suggestion_ids: suggestionIds,
    decision,
    notes,
  });
  return response.data;
}

export async function applyApprovedCorrections(runId, { includeAnomalyReviews = false } = {}) {
  const key = includeAnomalyReviews
    ? `apply-corrections:${runId}:anomalies`
    : `apply-corrections:${runId}`;
  return deduplicateRequest(key, async () => {
    const response = await api.post(
      `/analysis/${runId}/apply-corrections`,
      includeAnomalyReviews ? { include_anomaly_reviews: true } : undefined
    );
    return response.data;
  });
}

export async function changeMissingValueMethod(runId, columnName, methodKey) {
  const response = await api.post(`/analysis/${runId}/missing-values/change-method`, {
    column_name: columnName,
    method_key: methodKey,
  });
  return response.data;
}

export async function rescanDuplicates(
  runId,
  { keyColumns = null, compositeKeyColumns = null, similarityThreshold = 0.85 } = {}
) {
  const response = await api.post(`/analysis/${runId}/duplicates/rescan`, {
    key_columns: keyColumns,
    composite_key_columns: compositeKeyColumns,
    similarity_threshold: similarityThreshold,
  });
  return response.data;
}

export async function setDuplicateGroupAction(runId, groupId, action, primaryRow = null, notes = null) {
  const response = await api.post(`/analysis/${runId}/duplicates/${groupId}/action`, {
    action,
    primary_row: primaryRow,
    notes,
  });
  return response.data;
}

export async function rescanAnomalies(runId, thresholdConfig = {}) {
  const response = await api.post(`/analysis/${runId}/anomalies/rescan`, thresholdConfig);
  return response.data;
}

export async function setAnomalyAction(
  runId,
  suggestionId,
  action,
  replacementValue = null,
  notes = null
) {
  const response = await api.post(`/analysis/${runId}/anomalies/${suggestionId}/action`, {
    action,
    replacement_value: replacementValue,
    notes,
  });
  return response.data;
}

export async function applyAnomalyCorrection(runId, suggestionId) {
  return deduplicateRequest(`apply-anomaly:${runId}:${suggestionId}`, async () => {
    const response = await api.post(`/analysis/${runId}/anomalies/${suggestionId}/apply`);
    return response.data;
  });
}

export async function bulkAnomalyAction(runId, suggestionIds, action, notes = null) {
  const response = await api.post(`/analysis/${runId}/anomalies/bulk-action`, {
    suggestion_ids: suggestionIds,
    action,
    notes,
  });
  return response.data;
}

export async function rescanInvalidValues(runId, validationRules = {}) {
  const response = await api.post(`/analysis/${runId}/invalid-values/rescan`, {
    validation_rules: validationRules,
  });
  return response.data;
}

export async function getInvalidValueEditSuggestions(runId, suggestionId) {
  const response = await api.get(
    `/analysis/${runId}/invalid-values/${suggestionId}/edit-suggestions`
  );
  return response.data;
}

export async function setInvalidValueAction(
  runId,
  suggestionId,
  action,
  customValue = null,
  notes = null,
  extra = {}
) {
  const response = await api.post(`/analysis/${runId}/invalid-values/${suggestionId}/action`, {
    action,
    custom_value: customValue,
    notes,
    target_column_override: extra?.target_column_override || null,
    suggestion_source: extra?.suggestion_source || null,
    trust_tier: extra?.trust_tier || null,
    selected_reason: extra?.selected_reason || null,
  });
  return response.data;
}

export async function reanalyzeCleanedDataset(runId, exportId = null) {
  return deduplicateRequest(`reanalyze:${runId}:${exportId || 'latest'}`, async () => {
    const params = exportId ? { export_id: exportId } : {};
    const response = await api.post(`/analysis/${runId}/reanalyze-cleaned`, null, {
      params,
    });
    return response.data;
  });
}

export async function downloadCleanedDataset(runId, filename, exportId = null) {
  const params = exportId ? { export_id: exportId } : {};
  const response = await api.get(`/analysis/${runId}/cleaned/download`, {
    params,
    responseType: 'blob',
  });
  const blobUrl = window.URL.createObjectURL(new Blob([response.data]));
  const link = document.createElement('a');
  link.href = blobUrl;
  link.setAttribute('download', filename || 'cleaned_dataset.csv');
  document.body.appendChild(link);
  link.click();
  link.remove();
  window.URL.revokeObjectURL(blobUrl);
}
