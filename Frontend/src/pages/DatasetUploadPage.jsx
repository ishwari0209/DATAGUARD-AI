import React, { useRef, useState } from 'react';
import { Link, useNavigate } from 'react-router-dom';
import { motion, AnimatePresence } from 'framer-motion';
import {
  AlertCircle,
  ArrowLeft,
  ArrowRight,
  FileText,
  FolderOpen,
  ShieldCheck,
  Sparkles,
  UploadCloud,
  X,
} from 'lucide-react';
import DashboardLayout from '../components/layout/DashboardLayout';
import { MotionButton, PageTransition } from '../components/common/MotionPrimitives';
import { uploadUnifiedDataset } from '../services/datasetService';
import { extractApiError } from '../services/api';
import { useToast } from '../context/ToastContext';
import { formatBytes } from '../utils/formatters';

const MAX_FILE_SIZE_MB = 25;
const MAX_FILE_SIZE_BYTES = MAX_FILE_SIZE_MB * 1024 * 1024;
const ACCEPTED_EXTENSIONS = [
  'csv',
  'xlsx',
  'xls',
  'txt',
  'json',
  'jsonl',
  'zip',
  'jpg',
  'jpeg',
  'png',
  'webp',
  'bmp',
  'tiff',
  'tif',
  'gif',
];

export default function DatasetUploadPage() {
  const fileInputRef = useRef(null);
  const navigate = useNavigate();
  const toast = useToast();

  const [dragActive, setDragActive] = useState(false);
  const [selectedFiles, setSelectedFiles] = useState([]);
  const [datasetName, setDatasetName] = useState('');
  const [validationError, setValidationError] = useState('');
  const [uploading, setUploading] = useState(false);
  const [progress, setProgress] = useState(0);

  const validateClientFiles = (fileList) => {
    if (!fileList || fileList.length === 0) return 'Please select at least one file to upload.';
    for (const file of fileList) {
      const ext = file.name.split('.').pop()?.toLowerCase() || '';
      if (!ACCEPTED_EXTENSIONS.includes(ext)) {
        return `Unsupported format '.${ext}'. Accepted: CSV, XLSX, XLS, TXT, JSON, JSONL, ZIP, JPG, PNG, WebP, BMP, TIFF, GIF.`;
      }
      if (file.size === 0) {
        return `File "${file.name}" is empty (0 bytes).`;
      }
      if (file.size > MAX_FILE_SIZE_BYTES) {
        return `File "${file.name}" exceeds the maximum allowed size of ${MAX_FILE_SIZE_MB} MB.`;
      }
    }
    return '';
  };

  const handleFileSelection = (fileList) => {
    const arr = Array.from(fileList || []);
    setValidationError('');
    setProgress(0);
    const err = validateClientFiles(arr);
    if (err) {
      setSelectedFiles([]);
      setValidationError(err);
      toast.error(err, 'Validation Failed');
      return;
    }
    setSelectedFiles(arr);
    if (!datasetName) {
      setDatasetName(arr.length === 1 ? arr[0].name : `${arr[0].name.split('.')[0]}_dataset`);
    }
  };

  const handleDrop = (e) => {
    e.preventDefault();
    e.stopPropagation();
    setDragActive(false);
    if (uploading) return;
    if (e.dataTransfer?.files?.length) {
      handleFileSelection(e.dataTransfer.files);
    }
  };

  const handleUpload = async () => {
    if (selectedFiles.length === 0 || uploading) return;
    setUploading(true);
    setValidationError('');
    setProgress(5);

    try {
      const classification = await uploadUnifiedDataset(selectedFiles, {
        datasetName,
        onUploadProgress: (pct) => setProgress(Math.max(5, pct)),
      });
      setProgress(100);
      if (classification.status === 'completed') {
        toast.success(
          `Detected ${
            classification.detected_type === 'ambiguous'
              ? 'Ambiguous structure (manual selection required)'
              : `${classification.detected_type.toUpperCase()} dataset`
          }. Review classification before analysis.`,
          'Dataset Uploaded'
        );
      } else {
        toast.info(
          'Dataset uploaded securely. Running type detection in the background...',
          'Upload Complete'
        );
      }
      navigate(`/datasets/classify/${classification.pending_id}`, {
        state: { classification },
      });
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
    setSelectedFiles([]);
    setDatasetName('');
    setValidationError('');
    setProgress(0);
    if (fileInputRef.current) {
      fileInputRef.current.value = '';
    }
  };

  const totalSelectedBytes = selectedFiles.reduce((acc, f) => acc + (f.size || 0), 0);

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
          <div className="mt-2 flex flex-col justify-between gap-3 sm:flex-row sm:items-center">
            <div>
              <h1 className="text-2xl font-bold tracking-tight text-[#101828]">
                Upload Dataset
              </h1>
              <p className="mt-1 text-sm text-ink-muted">
                One unified upload flow. DataGuard AI inspects structure, files, images, and metadata to route Tabular, Text, Image, or Multimodal quality agents.
              </p>
            </div>
            <span className="inline-flex items-center gap-1.5 self-start rounded-full bg-[#EAF6FF] px-3 py-1 text-xs font-semibold text-sky-700">
              <Sparkles className="h-3.5 w-3.5" />
              Auto Type Detection
            </span>
          </div>
        </div>

        {/* Unified Dropzone Card */}
        <div className="rounded-2xl border border-sky-200/80 bg-white/95 p-6 shadow-card sm:p-8">
          <div className="mb-5">
            <label
              htmlFor="unified-dataset-name"
              className="mb-1.5 block text-xs font-semibold text-[#101828]"
            >
              Dataset Name (Optional)
            </label>
            <input
              id="unified-dataset-name"
              type="text"
              disabled={uploading}
              value={datasetName}
              onChange={(e) => setDatasetName(e.target.value)}
              placeholder="Defaults to uploaded filename (e.g. customer_reviews.csv, students.csv)"
              className="h-10 w-full rounded-xl border border-sky-200/90 bg-[#F5FAFF] px-3.5 text-sm text-[#101828] placeholder:text-ink-subtle focus:border-brand-400 focus:bg-white focus:outline-none focus:ring-2 focus:ring-brand-400/20"
            />
          </div>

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
            className={`relative flex flex-col items-center justify-center rounded-2xl border-2 border-dashed px-6 py-12 text-center transition-all ${
              dragActive
                ? 'border-brand-400 bg-[#EAF6FF]'
                : 'border-sky-200 bg-[#F6FBFF] hover:border-sky-300'
            }`}
          >
            <input
              ref={fileInputRef}
              type="file"
              multiple
              accept=".csv,.xlsx,.xls,.txt,.json,.jsonl,.zip,.jpg,.jpeg,.png,.webp,.bmp,.tiff,.tif,.gif"
              disabled={uploading}
              onChange={(e) => {
                if (e.target.files?.length) handleFileSelection(e.target.files);
              }}
              className="hidden"
            />

            <div className="flex h-14 w-14 items-center justify-center rounded-2xl border border-sky-200 bg-white text-sky-600 shadow-card">
              <UploadCloud className="h-7 w-7" />
            </div>

            <h2 className="mt-4 text-lg font-semibold text-[#101828]">
              Drag and drop Tabular, Text, Image, Audio, Conversional or Multimodal datasets here
            </h2>
            <p className="mt-1 text-xs text-ink-muted sm:text-sm">
              Upload single files, multiple images, images + CSV metadata, or a ZIP archive with nested folders.
            </p>

            <MotionButton
              type="button"
              disabled={uploading}
              onClick={() => fileInputRef.current?.click()}
              className="mt-5 inline-flex items-center gap-2 rounded-xl border border-sky-200 bg-white px-5 py-2.5 text-xs font-semibold text-[#101828] shadow-sm hover:bg-[#EAF6FF] disabled:opacity-60"
            >
              <FolderOpen className="h-4 w-4 text-sky-600" />
              Browse Files
            </MotionButton>

            <div className="mt-6 flex flex-wrap items-center justify-center gap-2.5 text-[11px] text-ink-subtle">
              <span className="rounded-full border border-sky-200/80 bg-white px-3.5 py-1">
                Tabular: <strong className="text-[#101828]">CSV, XLSX, XLS</strong>
              </span>
              <span className="rounded-full border border-sky-200/80 bg-white px-3.5 py-1">
                Text: <strong className="text-[#101828]">TXT, CSV, JSON, JSONL</strong>
              </span>
              <span className="rounded-full border border-sky-200/80 bg-white px-3.5 py-1">
                Image / Multimodal: <strong className="text-[#101828]">ZIP, JPG, PNG, WebP, BMP, TIFF, GIF</strong>
              </span>
              <span className="rounded-full border border-sky-200/80 bg-white px-3.5 py-1">
                Audio: <strong className="text-[#101828]">MP3, WAV, FLAC, OGG</strong>
              </span> 
               <span className="rounded-full border border-sky-200/80 bg-white px-3.5 py-1">
                Conversional: <strong className="text-[#101828]">MP3, WAV, FLAC, OGG</strong>
              </span> 
              <span className="rounded-full border border-sky-200/80 bg-white px-3.5 py-1">
                Max per file: <strong className="text-[#101828]">{MAX_FILE_SIZE_MB} MB</strong>
              </span>
            </div>
          </div>

          <div className="mt-4 flex items-center gap-2 text-xs text-ink-muted">
            <ShieldCheck className="h-4 w-4 shrink-0 text-emerald-600" />
            <span>
              Original uploaded bytes are preserved immutably without auto-lowercasing or destructive rewrites.
            </span>
          </div>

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

          <AnimatePresence>
            {selectedFiles.length > 0 && (
              <motion.div
                initial={{ opacity: 0, y: 8 }}
                animate={{ opacity: 1, y: 0 }}
                exit={{ opacity: 0 }}
                className="mt-5 rounded-2xl border border-sky-200 bg-[#F4FAFF] p-4"
              >
                <div className="flex flex-wrap items-center justify-between gap-3">
                  <div className="flex min-w-0 items-center gap-3">
                    <div className="flex h-10 w-10 shrink-0 items-center justify-center rounded-xl border border-sky-200 bg-white text-sky-600">
                      <FileText className="h-5 w-5" />
                    </div>
                    <div className="min-w-0">
                      <p className="truncate text-sm font-semibold text-[#101828]">
                        {datasetName || selectedFiles[0].name}
                      </p>
                      <p className="text-xs text-ink-subtle">
                        {selectedFiles.length} file(s) &bull; {formatBytes(totalSelectedBytes)} &bull; Ready for AI Dataset Type Detection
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
                          Detecting Dataset Type...
                        </>
                      ) : (
                        <>
                          Upload &amp; Classify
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
                          : 'Analyzing structure, columns & content distributions...'}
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
      </PageTransition>
    </DashboardLayout>
  );
}
