import React, { useRef, useState } from 'react';
import { Link } from 'react-router-dom';
import { motion, AnimatePresence } from 'framer-motion';
import {
  AlertCircle,
  ArrowLeft,
  ArrowRight,
  CheckCircle2,
  FileSpreadsheet,
  FolderOpen,
  UploadCloud,
  X,
} from 'lucide-react';
import DashboardLayout from '../components/layout/DashboardLayout';
import DatasetPreviewTable from '../components/datasets/DatasetPreviewTable';
import { MotionButton, PageTransition } from '../components/common/MotionPrimitives';
import { uploadDataset } from '../services/datasetService';
import { extractApiError } from '../services/api';
import { useToast } from '../context/ToastContext';
import { formatBytes } from '../utils/formatters';

const MAX_FILE_SIZE_MB = 25;
const MAX_FILE_SIZE_BYTES = MAX_FILE_SIZE_MB * 1024 * 1024;
const ACCEPTED_EXTENSIONS = ['csv', 'xlsx'];

export default function DatasetUploadPage() {
  const fileInputRef = useRef(null);
  const toast = useToast();

  const [dragActive, setDragActive] = useState(false);
  const [selectedFile, setSelectedFile] = useState(null);
  const [validationError, setValidationError] = useState('');
  const [uploading, setUploading] = useState(false);
  const [progress, setProgress] = useState(0);
  const [uploadResult, setUploadResult] = useState(null);

  const validateClientFile = (file) => {
    if (!file) return 'Please select a file to upload.';
    const ext = file.name.split('.').pop()?.toLowerCase() || '';
    if (!ACCEPTED_EXTENSIONS.includes(ext)) {
      return 'Unsupported file extension. Please upload a .csv or .xlsx file.';
    }
    if (file.size === 0) {
      return 'The selected file is empty.';
    }
    if (file.size > MAX_FILE_SIZE_BYTES) {
      return `File exceeds the maximum allowed size of ${MAX_FILE_SIZE_MB} MB.`;
    }
    return '';
  };

  const handleFileSelection = (file) => {
    setValidationError('');
    setUploadResult(null);
    setProgress(0);

    const err = validateClientFile(file);
    if (err) {
      setSelectedFile(null);
      setValidationError(err);
      toast.error(err, 'Validation Failed');
      return;
    }
    setSelectedFile(file);
  };

  const handleDrop = (e) => {
    e.preventDefault();
    e.stopPropagation();
    setDragActive(false);
    if (uploading) return;
    const droppedFile = e.dataTransfer?.files?.[0];
    if (droppedFile) {
      handleFileSelection(droppedFile);
    }
  };

  const handleUpload = async () => {
    if (!selectedFile) return;
    setUploading(true);
    setValidationError('');
    setProgress(5);

    try {
      const response = await uploadDataset(selectedFile, (pct) => {
        setProgress(Math.max(5, pct));
      });
      setProgress(100);
      setUploadResult(response);
      toast.success(
        `"${response.dataset.filename}" passed structural validation.`,
        'Dataset Uploaded'
      );
    } catch (err) {
      const message = extractApiError(err, 'Dataset validation or upload failed.');
      setValidationError(message);
      setProgress(0);
      toast.error(message, 'Upload Failed');
    } finally {
      setUploading(false);
    }
  };

  const resetUpload = () => {
    setSelectedFile(null);
    setUploadResult(null);
    setValidationError('');
    setProgress(0);
    if (fileInputRef.current) {
      fileInputRef.current.value = '';
    }
  };

  return (
    <DashboardLayout>
      <PageTransition className="space-y-6">
        <div className="rounded-2xl border border-sky-200/80 bg-white/95 p-6 shadow-card">
          <Link
            to="/datasets"
            className="inline-flex items-center gap-1.5 text-xs font-semibold text-sky-700 hover:text-sky-800"
          >
            <ArrowLeft className="h-3.5 w-3.5" />
            Back to Datasets
          </Link>
          <h1 className="mt-2 text-2xl font-bold tracking-tight text-[#101828]">
            Upload Dataset
          </h1>
          <p className="mt-1 text-sm text-ink-muted">
            Validate file integrity, column headers, and data types before analysis.
          </p>
        </div>

        {/* Upload Dropzone Card */}
        {!uploadResult && (
          <div className="rounded-2xl border border-sky-200/80 bg-white/95 p-6 shadow-card sm:p-8">
            <div
              onDragOver={(e) => {
                e.preventDefault();
                if (!uploading) setDragActive(true);
              }}
              onDragLeave={(e) => {
                e.preventDefault();
                setDragActive(false);
              }}
              onDrop={handleDrop}
              className={`relative flex flex-col items-center justify-center rounded-2xl border-2 border-dashed px-6 py-14 text-center transition-all ${
                dragActive
                  ? 'border-brand-400 bg-[#EAF6FF]'
                  : 'border-sky-200 bg-[#F6FBFF] hover:border-sky-300'
              }`}
            >
              <input
                ref={fileInputRef}
                type="file"
                accept=".csv,.xlsx"
                disabled={uploading}
                onChange={(e) => {
                  const f = e.target.files?.[0];
                  if (f) handleFileSelection(f);
                }}
                className="hidden"
              />

              <div className="flex h-14 w-14 items-center justify-center rounded-2xl border border-sky-200 bg-white text-sky-600 shadow-card">
                <UploadCloud className="h-7 w-7" />
              </div>

              <h2 className="mt-4 text-lg font-semibold text-[#101828]">
                Drag and drop your dataset here
              </h2>
              <p className="mt-1 text-xs text-ink-muted sm:text-sm">
                Or browse files from your computer to validate and preview.
              </p>

              <MotionButton
                type="button"
                disabled={uploading}
                onClick={() => fileInputRef.current?.click()}
                className="mt-6 inline-flex items-center gap-2 rounded-xl border border-sky-200 bg-white px-5 py-2.5 text-xs font-semibold text-[#101828] shadow-sm hover:bg-[#EAF6FF] disabled:opacity-60"
              >
                <FolderOpen className="h-4 w-4 text-sky-600" />
                Browse Files
              </MotionButton>

              <div className="mt-6 flex flex-wrap items-center justify-center gap-3 text-[11px] text-ink-subtle">
                <span className="rounded-full border border-sky-200/80 bg-white px-3.5 py-1">
                  Accepted formats: <strong className="text-[#101828]">CSV, XLSX</strong>
                </span>
                <span className="rounded-full border border-sky-200/80 bg-white px-3.5 py-1">
                  Maximum size: <strong className="text-[#101828]">{MAX_FILE_SIZE_MB} MB</strong>
                </span>
              </div>
            </div>

            {/* Validation Error */}
            <AnimatePresence>
              {validationError && (
                <motion.div
                  initial={{ opacity: 0, y: 6 }}
                  animate={{ opacity: 1, y: 0 }}
                  exit={{ opacity: 0 }}
                  className="mt-4 flex items-start gap-2.5 rounded-xl border border-rose-200 bg-rose-50 p-3.5 text-xs text-rose-700"
                >
                  <AlertCircle className="mt-0.5 h-4 w-4 shrink-0 text-rose-600" />
                  <span>{validationError}</span>
                </motion.div>
              )}
            </AnimatePresence>

            {/* Selected File & Progress */}
            <AnimatePresence>
              {selectedFile && (
                <motion.div
                  initial={{ opacity: 0, y: 8 }}
                  animate={{ opacity: 1, y: 0 }}
                  exit={{ opacity: 0 }}
                  className="mt-5 rounded-2xl border border-sky-200 bg-[#F4FAFF] p-4"
                >
                  <div className="flex flex-wrap items-center justify-between gap-3">
                    <div className="flex min-w-0 items-center gap-3">
                      <div className="flex h-10 w-10 shrink-0 items-center justify-center rounded-xl border border-sky-200 bg-white text-sky-600">
                        <FileSpreadsheet className="h-5 w-5" />
                      </div>
                      <div className="min-w-0">
                        <p className="truncate text-sm font-semibold text-[#101828]">
                          {selectedFile.name}
                        </p>
                        <p className="text-xs text-ink-subtle">
                          {formatBytes(selectedFile.size)} &bull; Ready for server-side Pandas validation
                        </p>
                      </div>
                    </div>

                    <div className="flex items-center gap-2">
                      {!uploading && (
                        <button
                          type="button"
                          onClick={resetUpload}
                          className="rounded-lg p-1.5 text-slate-400 hover:bg-white hover:text-[#101828]"
                          aria-label="Remove selected file"
                        >
                          <X className="h-4 w-4" />
                        </button>
                      )}
                      <MotionButton
                        type="button"
                        disabled={uploading}
                        onClick={handleUpload}
                        className="inline-flex items-center gap-2 rounded-xl bg-[#101828] px-5 py-2.5 text-xs font-semibold text-white shadow-sm hover:bg-[#1D2939] disabled:opacity-60"
                      >
                        {uploading ? (
                          <>
                            <span className="h-3.5 w-3.5 animate-spin rounded-full border-2 border-white/30 border-t-white" />
                            Validating...
                          </>
                        ) : (
                          <>
                            Upload &amp; Validate
                            <ArrowRight className="h-3.5 w-3.5 text-brand-400" />
                          </>
                        )}
                      </MotionButton>
                    </div>
                  </div>

                  {uploading && (
                    <div className="mt-4 space-y-1.5">
                      <div className="flex items-center justify-between text-[11px] font-medium text-ink-muted">
                        <span>
                          {progress < 100
                            ? 'Uploading dataset...'
                            : 'Running Pandas structural validation...'}
                        </span>
                        <span className="font-mono">{progress}%</span>
                      </div>
                      <div className="h-2 w-full overflow-hidden rounded-full bg-sky-100">
                        <motion.div
                          initial={{ width: 0 }}
                          animate={{ width: `${progress}%` }}
                          transition={{ duration: 0.2 }}
                          className="h-full rounded-full bg-gradient-to-r from-[#0EA5E9] to-[#38BDF8]"
                        />
                      </div>
                    </div>
                  )}
                </motion.div>
              )}
            </AnimatePresence>
          </div>
        )}

        {/* Post-Upload Preview */}
        {uploadResult && (
          <motion.div
            initial={{ opacity: 0, y: 12 }}
            animate={{ opacity: 1, y: 0 }}
            className="space-y-5"
          >
            <div className="flex flex-col justify-between gap-4 rounded-2xl border border-emerald-200 bg-emerald-50/80 p-5 sm:flex-row sm:items-center">
              <div className="flex items-center gap-3.5">
                <div className="flex h-10 w-10 shrink-0 items-center justify-center rounded-xl bg-emerald-600 text-white shadow-sm">
                  <CheckCircle2 className="h-5 w-5" />
                </div>
                <div>
                  <p className="text-sm font-semibold text-emerald-950">
                    {uploadResult.message}
                  </p>
                  <p className="text-xs text-emerald-800">
                    Original dataset preserved securely without modification.
                  </p>
                </div>
              </div>
              <div className="flex flex-wrap items-center gap-2.5">
                <button
                  type="button"
                  onClick={resetUpload}
                  className="rounded-xl border border-emerald-300 bg-white px-4 py-2 text-xs font-semibold text-emerald-900 hover:bg-emerald-50"
                >
                  Upload Another
                </button>
                <Link
                  to={`/datasets/${uploadResult.dataset.id}`}
                  className="inline-flex items-center gap-1.5 rounded-xl bg-[#101828] px-4 py-2 text-xs font-semibold text-white hover:bg-[#1D2939]"
                >
                  Open Dataset Page
                  <ArrowRight className="h-3.5 w-3.5 text-brand-400" />
                </Link>
              </div>
            </div>

            <DatasetPreviewTable
              dataset={uploadResult.dataset}
              columns={uploadResult.columns}
              rows={uploadResult.rows}
              previewRowCount={uploadResult.preview_row_count}
            />
          </motion.div>
        )}
      </PageTransition>
    </DashboardLayout>
  );
}
