import api from './api';

export async function fetchCurrentUser(customHeaders = {}) {
  const response = await api.get('/users/me', { headers: customHeaders });
  return response.data;
}

export async function uploadDataset(file, onUploadProgress) {
  const formData = new FormData();
  formData.append('file', file);

  const response = await api.post('/datasets/upload', formData, {
    headers: {
      'Content-Type': 'multipart/form-data',
    },
    onUploadProgress: (progressEvent) => {
      if (onUploadProgress && progressEvent.total) {
        const percent = Math.round(
          (progressEvent.loaded * 100) / progressEvent.total
        );
        onUploadProgress(percent);
      }
    },
  });
  return response.data;
}

export async function listDatasets({
  search = '',
  date_filter = 'all',
  sort_by = 'created_at',
  sort_order = 'desc',
} = {}) {
  const params = { date_filter, sort_by, sort_order };
  if (search?.trim()) {
    params.search = search.trim();
  }
  const response = await api.get('/datasets', { params });
  return response.data;
}

export async function getDatasetDetail(datasetId) {
  const response = await api.get(`/datasets/${datasetId}`);
  return response.data;
}

export async function getDatasetPreview(datasetId, limit = 20) {
  const response = await api.get(`/datasets/${datasetId}/preview`, {
    params: { limit },
  });
  return response.data;
}

export async function deleteDataset(datasetId) {
  const response = await api.delete(`/datasets/${datasetId}`);
  return response.data;
}

export async function getDatasetColumns(datasetId) {
  const response = await api.get(`/datasets/${datasetId}/columns`);
  return response.data;
}

export async function getValidationRules(datasetId) {
  const response = await api.get(`/datasets/${datasetId}/rules`);
  return response.data;
}

export async function suggestValidationRules(datasetId) {
  const response = await api.post(`/datasets/${datasetId}/rules/suggest`);
  return response.data;
}

export async function createCustomValidationRule(datasetId, payload) {
  const response = await api.post(`/datasets/${datasetId}/rules`, payload);
  return response.data;
}

export async function updateValidationRule(datasetId, ruleId, payload) {
  const response = await api.put(`/datasets/${datasetId}/rules/${ruleId}`, payload);
  return response.data;
}

export async function deleteValidationRule(datasetId, ruleId) {
  const response = await api.delete(`/datasets/${datasetId}/rules/${ruleId}`);
  return response.data;
}

export async function checkApiHealth() {
  const response = await api.get('/health');
  return response.data;
}

export async function uploadUnifiedDataset(
  fileOrFiles,
  { datasetName = '', delimiter = '', onUploadProgress } = {}
) {
  const formData = new FormData();
  const list = Array.isArray(fileOrFiles)
    ? fileOrFiles
    : fileOrFiles instanceof FileList
    ? Array.from(fileOrFiles)
    : [fileOrFiles];

  if (list.length === 1) {
    formData.append('file', list[0]);
  } else {
    list.forEach((f) => {
      const relName =
        typeof f.webkitRelativePath === 'string' && f.webkitRelativePath.trim()
          ? f.webkitRelativePath
          : f.name;
      formData.append('files', f, relName);
    });
  }
  if (datasetName && datasetName.trim()) {
    formData.append('dataset_name', datasetName.trim());
  }
  if (delimiter) {
    formData.append('delimiter', delimiter);
  }

  const response = await api.post('/datasets/unified/upload', formData, {
    headers: { 'Content-Type': 'multipart/form-data' },
    onUploadProgress: (progressEvent) => {
      if (onUploadProgress && progressEvent.total) {
        const percent = Math.round((progressEvent.loaded * 100) / progressEvent.total);
        onUploadProgress(percent);
      }
    },
  });
  return response.data;
}

export async function getStagedClassification(pendingId) {
  const response = await api.get(`/datasets/unified/${pendingId}`);
  return response.data;
}

export async function getClassificationStatus(pendingId) {
  const response = await api.get(`/datasets/unified/${pendingId}/status`);
  return response.data;
}

export async function retryDatasetClassification(pendingId) {
  const response = await api.post(`/datasets/unified/${pendingId}/retry`);
  return response.data;
}

export async function previewCsvDelimiter(pendingId, delimiter) {
  const response = await api.post(`/datasets/unified/${pendingId}/preview-delimiter`, {
    delimiter,
  });
  return response.data;
}

export async function confirmDatasetClassification(pendingId, payload) {
  const response = await api.post(`/datasets/unified/${pendingId}/confirm`, payload);
  return response.data;
}

export async function listUnifiedDatasets({
  type_filter = 'all',
  search = '',
  date_filter = 'all',
  sort_by = 'created_at',
  sort_order = 'desc',
} = {}) {
  const params = { type_filter, date_filter, sort_by, sort_order };
  if (search?.trim()) {
    params.search = search.trim();
  }
  const response = await api.get('/datasets/unified', { params });
  return response.data;
}

export async function listUnifiedAnalyses({ type_filter = 'all' } = {}) {
  const response = await api.get('/analysis/unified', { params: { type_filter } });
  return response.data;
}
