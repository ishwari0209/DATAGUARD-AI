import api from './api';

export async function uploadBenchmark({
  name = '',
  description = '',
  corruptedFile,
  cleanFile = null,
  cleanedFile = null,
  annotationsJson = '',
  datasetTypeHint = '',
}) {
  const formData = new FormData();
  formData.append('corrupted_file', corruptedFile);
  if (cleanFile) {
    formData.append('clean_file', cleanFile);
  }
  if (cleanedFile) {
    formData.append('cleaned_file', cleanedFile);
  }
  if (name) {
    formData.append('name', name);
  }
  if (description) {
    formData.append('description', description);
  }
  if (annotationsJson && annotationsJson.trim()) {
    formData.append('annotations_json', annotationsJson.trim());
  }
  if (datasetTypeHint && datasetTypeHint.trim()) {
    formData.append('dataset_type_hint', datasetTypeHint.trim());
  }

  const response = await api.post('/evaluation/benchmark/upload', formData, {
    headers: { 'Content-Type': 'multipart/form-data' },
  });
  return response.data;
}

export async function listBenchmarks() {
  const response = await api.get('/evaluation/benchmarks');
  return response.data;
}

export async function listCompletedRuns(datasetType = null) {
  const response = await api.get('/evaluation/completed-runs', {
    params: datasetType ? { dataset_type: datasetType } : {},
  });
  return response.data;
}

export async function getBenchmarkDetail(benchmarkId) {
  const response = await api.get(`/evaluation/benchmarks/${benchmarkId}`);
  return response.data;
}

export async function runEvaluation(payload) {
  const response = await api.post('/evaluation/run', payload);
  return response.data;
}

export async function listEvaluationHistory() {
  const response = await api.get('/evaluation/history');
  return response.data;
}

export async function getEvaluationRun(evaluationId) {
  const response = await api.get(`/evaluation/${evaluationId}`);
  return response.data;
}

export async function getEvaluationStatus(evaluationId) {
  const response = await api.get(`/evaluation/${evaluationId}/status`);
  return response.data;
}

export async function getEvaluationDetection(evaluationId) {
  const response = await api.get(`/evaluation/${evaluationId}/detection`);
  return response.data;
}

export async function getEvaluationCorrections(evaluationId) {
  const response = await api.get(`/evaluation/${evaluationId}/corrections`);
  return response.data;
}

export async function getEvaluationPreservation(evaluationId) {
  const response = await api.get(`/evaluation/${evaluationId}/preservation`);
  return response.data;
}

export async function getEvaluationEfficiency(evaluationId) {
  const response = await api.get(`/evaluation/${evaluationId}/efficiency`);
  return response.data;
}

export async function getEvaluationModelPerformance(evaluationId) {
  const response = await api.get(`/evaluation/${evaluationId}/model-performance`);
  return response.data;
}

export async function downloadEvaluationReport(evaluationId, format = 'markdown') {
  const response = await api.get(`/evaluation/${evaluationId}/report`, {
    params: { format },
    responseType: 'blob',
  });
  const ext = format === 'json' ? 'json' : 'md';
  const blobUrl = window.URL.createObjectURL(new Blob([response.data]));
  const link = document.createElement('a');
  link.href = blobUrl;
  link.setAttribute('download', `dataguard_evaluation_${evaluationId}.${ext}`);
  document.body.appendChild(link);
  link.click();
  link.remove();
  window.URL.revokeObjectURL(blobUrl);
}
