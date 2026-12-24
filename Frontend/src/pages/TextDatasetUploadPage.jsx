import { useRef, useState } from 'react';
import { Link, useNavigate } from 'react-router-dom';
import {
  ArrowLeft,
  UploadCloud,
  FileText,
  AlertTriangle,
  Loader2,
  ShieldCheck,
} from 'lucide-react';
import { uploadTextDataset } from '../services/textDatasetService';
import { extractApiError } from '../services/api';

const ALLOWED_EXTENSIONS = ['.txt', '.csv', '.json', '.jsonl'];
const MAX_SIZE_BYTES = 25 * 1024 * 1024;

export default function TextDatasetUploadPage() {
  const navigate = useNavigate();
  const fileInputRef = useRef(null);

  const [selectedFile, setSelectedFile] = useState(null);
  const [dragActive, setDragActive] = useState(false);
  const [textColumnHint, setTextColumnHint] = useState('');
  const [labelColumnHint, setLabelColumnHint] = useState('');
  const [uploading, setUploading] = useState(false);
  const [progress, setProgress] = useState(0);
  const [error, setError] = useState('');

  const validateSelectedFile = (file) => {
    if (!file) return false;
    const lowerName = file.name.toLowerCase();
    const hasValidExt = ALLOWED_EXTENSIONS.some((ext) => lowerName.endsWith(ext));
    if (!hasValidExt) {
      setError('Unsupported file format. Allowed formats: TXT, CSV, JSON, JSONL.');
      return false;
    }
    if (file.size === 0) {
      setError('Uploaded file is empty (0 bytes).');
      return false;
    }
    if (file.size > MAX_SIZE_BYTES) {
      setError('File exceeds maximum allowed limit of 25 MB.');
      return false;
    }
    setError('');
    setSelectedFile(file);
    return true;
  };

  const handleDrop = (e) => {
    e.preventDefault();
    e.stopPropagation();
    setDragActive(false);
    const file = e.dataTransfer?.files?.[0];
    if (file) {
      validateSelectedFile(file);
    }
  };

  const handleUpload = async (e) => {
    e.preventDefault();
    if (!selectedFile) {
      setError('Please choose a TXT, CSV, JSON, or JSONL file first.');
      return;
    }

    try {
      setUploading(true);
      setProgress(5);
      setError('');
      const created = await uploadTextDataset(selectedFile, {
        selectedTextColumn: textColumnHint.trim() || undefined,
        selectedLabelColumn: labelColumnHint.trim() || undefined,
        onUploadProgress: (pct) => setProgress(pct),
      });
      navigate(`/text-datasets/${created.id}`);
    } catch (err) {
      setError(extractApiError(err, 'Failed to upload text dataset.'));
      setProgress(0);
    } finally {
      setUploading(false);
    }
  };

  return (
    <div className="max-w-3xl mx-auto space-y-6">
      <div className="flex items-center justify-between gap-4">
        <div>
          <Link
            to="/text-datasets"
            className="inline-flex items-center gap-1.5 text-xs font-medium text-slate-400 hover:text-indigo-300 mb-2"
          >
            <ArrowLeft className="w-3.5 h-3.5" />
            Back to Text Datasets
          </Link>
          <h1 className="text-2xl font-bold text-slate-100">Upload Text Dataset</h1>
          <p className="text-sm text-slate-400 mt-1">
            Phase 1 preserves your raw text verbatim—no automatic casing, punctuation stripping, or destructive edits.
          </p>
        </div>
      </div>

      {error && (
        <div className="rounded-xl border border-rose-500/30 bg-rose-500/10 p-4 text-sm text-rose-300 flex items-center gap-2.5">
          <AlertTriangle className="w-4 h-4 shrink-0" />
          <span>{error}</span>
        </div>
      )}

      <form onSubmit={handleUpload} className="space-y-6">
        <div
          onDragOver={(e) => {
            e.preventDefault();
            setDragActive(true);
          }}
          onDragLeave={() => setDragActive(false)}
          onDrop={handleDrop}
          onClick={() => fileInputRef.current?.click()}
          className={`cursor-pointer rounded-2xl border-2 border-dashed p-10 text-center transition ${
            dragActive
              ? 'border-indigo-400 bg-indigo-500/10'
              : 'border-slate-700 bg-slate-900/60 hover:border-indigo-500/60 hover:bg-slate-900/80'
          }`}
        >
          <input
            ref={fileInputRef}
            type="file"
            accept=".txt,.csv,.json,.jsonl,text/plain,text/csv,application/json"
            className="hidden"
            onChange={(e) => {
              const file = e.target.files?.[0];
              if (file) validateSelectedFile(file);
            }}
          />

          <UploadCloud className="w-12 h-12 text-indigo-400 mx-auto mb-3" />
          {selectedFile ? (
            <div className="space-y-1">
              <div className="inline-flex items-center gap-2 px-3 py-1 rounded-full bg-indigo-500/15 border border-indigo-500/30 text-indigo-200 text-sm font-medium">
                <FileText className="w-4 h-4" />
                {selectedFile.name}
              </div>
              <p className="text-xs text-slate-400">
                {(selectedFile.size / 1024).toFixed(1)} KB • Click to replace file
              </p>
            </div>
          ) : (
            <div className="space-y-1.5">
              <p className="text-base font-medium text-slate-200">
                Drag and drop your text dataset here, or click to browse
              </p>
              <p className="text-xs text-slate-400">
                Supported formats: TXT, CSV, JSON, JSONL (max 25 MB)
              </p>
            </div>
          )}
        </div>

        <div className="rounded-2xl border border-slate-800 bg-slate-900/70 p-5 space-y-4">
          <h2 className="text-sm font-semibold text-slate-200">
            Optional Field Hints (Configurable Again on Preview)
          </h2>
          <div className="grid grid-cols-1 sm:grid-cols-2 gap-4">
            <div>
              <label className="block text-xs text-slate-400 mb-1.5">
                Primary Text Column / Field (CSV, JSON, JSONL)
              </label>
              <input
                type="text"
                value={textColumnHint}
                onChange={(e) => setTextColumnHint(e.target.value)}
                placeholder="Auto-detected if left blank (e.g. text, review)"
                className="w-full px-3.5 py-2 rounded-xl bg-slate-950/70 border border-slate-800 text-sm text-slate-100 placeholder-slate-500 focus:outline-none focus:border-indigo-500"
              />
            </div>
            <div>
              <label className="block text-xs text-slate-400 mb-1.5">
                Optional Label / Category Column
              </label>
              <input
                type="text"
                value={labelColumnHint}
                onChange={(e) => setLabelColumnHint(e.target.value)}
                placeholder="Optional (e.g. label, sentiment, category)"
                className="w-full px-3.5 py-2 rounded-xl bg-slate-950/70 border border-slate-800 text-sm text-slate-100 placeholder-slate-500 focus:outline-none focus:border-indigo-500"
              />
            </div>
          </div>

          <div className="flex items-start gap-2.5 text-xs text-slate-400 pt-1">
            <ShieldCheck className="w-4 h-4 text-emerald-400 shrink-0 mt-0.5" />
            <span>
              Original files remain immutable. For CSV, JSON, and JSONL files you can switch the selected text column and configure valid labels on the Preview screen before launching agents.
            </span>
          </div>
        </div>

        {uploading && (
          <div className="rounded-xl border border-slate-800 bg-slate-900/70 p-4 space-y-2">
            <div className="flex justify-between text-xs text-slate-300">
              <span>Uploading and preprocessing dataset...</span>
              <span>{progress}%</span>
            </div>
            <div className="h-2 rounded-full bg-slate-800 overflow-hidden">
              <div
                className="h-full bg-indigo-500 transition-all duration-200"
                style={{ width: `${progress}%` }}
              />
            </div>
          </div>
        )}

        <div className="flex justify-end gap-3">
          <Link
            to="/text-datasets"
            className="px-4 py-2.5 rounded-xl bg-slate-800 hover:bg-slate-700 text-sm text-slate-200 transition"
          >
            Cancel
          </Link>
          <button
            type="submit"
            disabled={uploading || !selectedFile}
            className="inline-flex items-center gap-2 px-5 py-2.5 rounded-xl bg-indigo-600 hover:bg-indigo-500 disabled:opacity-50 disabled:cursor-not-allowed text-white text-sm font-medium transition shadow-lg shadow-indigo-600/20"
          >
            {uploading && <Loader2 className="w-4 h-4 animate-spin" />}
            Upload & Preview Dataset
          </button>
        </div>
      </form>
    </div>
  );
}
