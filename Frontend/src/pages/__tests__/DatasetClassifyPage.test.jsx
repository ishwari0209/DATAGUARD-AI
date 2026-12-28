import { describe, expect, it, vi, beforeEach } from 'vitest';
import { fireEvent, render, screen, waitFor } from '@testing-library/react';
import { MemoryRouter, Route, Routes } from 'react-router-dom';
import DatasetClassifyPage from '../DatasetClassifyPage';

const mockGetStatus = vi.fn();
const mockConfirm = vi.fn();
const mockRetry = vi.fn();
const mockPreviewDelimiter = vi.fn();

vi.mock('../../components/layout/DashboardLayout', () => ({
  default: ({ children }) => <div data-testid="dashboard-layout">{children}</div>,
}));

vi.mock('../../components/common/MotionPrimitives', () => ({
  PageTransition: ({ children, className }) => <div className={className}>{children}</div>,
}));

vi.mock('../../context/ToastContext', () => ({
  useToast: () => ({ success: vi.fn(), error: vi.fn(), info: vi.fn() }),
}));

vi.mock('../../services/datasetService', () => ({
  getClassificationStatus: (...args) => mockGetStatus(...args),
  confirmDatasetClassification: (...args) => mockConfirm(...args),
  retryDatasetClassification: (...args) => mockRetry(...args),
  previewCsvDelimiter: (...args) => mockPreviewDelimiter(...args),
}));

const CANDIDATE_PIPELINES = {
  tabular: ['Missing Value Agent', 'Duplicate Agent', 'Anomaly Agent'],
  text: ['Missing Text Agent', 'Duplicate Text Agent', 'Text Noise Agent'],
  image: ['Missing Image Agent', 'Duplicate Image Agent', 'Image Quality Agent'],
  audio: [
    'Missing Audio Detection Agent',
    'Duplicate Audio Detection Agent',
    'Audio Quality Detection Agent',
    'Audio Supervisor Agent',
  ],
  multimodal: [
    'Missing Image Agent',
    'Duplicate Image Agent',
    'Duplicate Text Agent',
    'Tabular Metadata Agents',
    'Multimodal Supervisor Agent',
  ],
  conversational: [
    'Missing Text Agent (Reused)',
    'Duplicate Text Agent (Reused)',
    'Conversation Structure Agent',
    'Conversation Consistency Agent',
    'Conversational Supervisor Agent',
  ],
};

function makeClassification({
  detectedType,
  supportedTypes,
  filename = 'dataset.csv',
  fileType = 'csv',
  signals = { numeric_like_columns: ['price'], free_text_columns: [] },
  reason = `Detected as ${detectedType} from content analysis.`,
}) {
  return {
    pending_id: 'pend-123',
    status: 'completed',
    current_stage: 'completed',
    filename,
    file_type: fileType,
    file_size: 8192,
    duration_ms: 42,
    detected_type: detectedType,
    supported_types: supportedTypes,
    confidence: 0.96,
    signals,
    available_columns: ['id', 'image_path', 'caption', 'label'],
    sample_preview: [],
    recommended_image_column: 'image_path',
    recommended_text_column: 'caption',
    recommended_label_column: 'label',
    classification_reason: reason,
    candidate_pipelines: CANDIDATE_PIPELINES,
  };
}

function renderClassifyPage() {
  return render(
    <MemoryRouter initialEntries={['/datasets/classify/pend-123']}>
      <Routes>
        <Route path="/datasets/classify/:pendingId" element={<DatasetClassifyPage />} />
      </Routes>
    </MemoryRouter>
  );
}

describe('DatasetClassifyPage conditional single-pipeline display', () => {
  beforeEach(() => {
    vi.clearAllMocks();
  });

  it('shows ONLY Tabular Data Quality Pipeline when detected type is tabular', async () => {
    mockGetStatus.mockResolvedValue(
      makeClassification({
        detectedType: 'tabular',
        supportedTypes: ['tabular', 'text'],
        filename: 'sales.csv',
      })
    );

    renderClassifyPage();

    await waitFor(() => {
      expect(screen.getByTestId('pipeline-card-tabular')).toBeInTheDocument();
    });
    expect(screen.getByText('Tabular Data Quality Pipeline')).toBeInTheDocument();
    expect(screen.queryByText('Text Data Quality Pipeline')).not.toBeInTheDocument();
    expect(screen.queryByText('Image Data Quality Pipeline')).not.toBeInTheDocument();
    expect(screen.queryByText('Multimodal Data Quality Pipeline')).not.toBeInTheDocument();
    expect(screen.queryByText(/is not supported by this pipeline/i)).not.toBeInTheDocument();

    expect(screen.getByText('96%')).toBeInTheDocument();
    expect(screen.getByText('Missing Value Agent')).toBeInTheDocument();
    expect(screen.getByText(/Detected as tabular/i)).toBeInTheDocument();
  });

  it('shows ONLY Text Data Quality Pipeline when detected type is text', async () => {
    mockGetStatus.mockResolvedValue(
      makeClassification({
        detectedType: 'text',
        supportedTypes: ['text'],
        filename: 'reviews.jsonl',
        fileType: 'jsonl',
      })
    );

    renderClassifyPage();

    await waitFor(() => {
      expect(screen.getByTestId('pipeline-card-text')).toBeInTheDocument();
    });
    expect(screen.getByText('Text Data Quality Pipeline')).toBeInTheDocument();
    expect(screen.queryByText('Tabular Data Quality Pipeline')).not.toBeInTheDocument();
    expect(screen.queryByText('Image Data Quality Pipeline')).not.toBeInTheDocument();
    expect(screen.queryByText('Multimodal Data Quality Pipeline')).not.toBeInTheDocument();
    expect(screen.getByText('Duplicate Text Agent')).toBeInTheDocument();
  });

  it('shows ONLY Image Data Quality Pipeline when detected type is image', async () => {
    mockGetStatus.mockResolvedValue(
      makeClassification({
        detectedType: 'image',
        supportedTypes: ['image'],
        filename: 'photos.zip',
        fileType: 'zip',
        signals: { image_count: 12, formats: ['PNG', 'JPEG'] },
      })
    );

    renderClassifyPage();

    await waitFor(() => {
      expect(screen.getByTestId('pipeline-card-image')).toBeInTheDocument();
    });
    expect(screen.getByText('Image Data Quality Pipeline')).toBeInTheDocument();
    expect(screen.queryByText('Tabular Data Quality Pipeline')).not.toBeInTheDocument();
    expect(screen.queryByText('Text Data Quality Pipeline')).not.toBeInTheDocument();
    expect(screen.queryByText('Multimodal Data Quality Pipeline')).not.toBeInTheDocument();
    expect(screen.getByText('Image Quality Agent')).toBeInTheDocument();
  });

  it('shows ONLY Multimodal Data Quality Pipeline for sample_multimodal_dataset.zip and updates when user switches type manually', async () => {
    mockGetStatus.mockResolvedValue(
      makeClassification({
        detectedType: 'multimodal',
        supportedTypes: ['multimodal', 'image'],
        filename: 'sample_multimodal_dataset.zip',
        fileType: 'zip',
        signals: { image_count: 20, formats: ['PNG'] },
        reason: 'Multimodal dataset detected: 20 image files paired with metadata CSV.',
      })
    );

    renderClassifyPage();

    await waitFor(() => {
      expect(screen.getByTestId('pipeline-card-multimodal')).toBeInTheDocument();
    });
    expect(screen.getByText('Multimodal Data Quality Pipeline')).toBeInTheDocument();
    expect(screen.queryByText('Tabular Data Quality Pipeline')).not.toBeInTheDocument();
    expect(screen.queryByText('Text Data Quality Pipeline')).not.toBeInTheDocument();
    expect(screen.queryByText('Image Data Quality Pipeline')).not.toBeInTheDocument();
    expect(screen.getByText('Multimodal Supervisor Agent')).toBeInTheDocument();
    expect(screen.getByText(/Images: 20/i)).toBeInTheDocument();
    expect(screen.getByText(/Multimodal dataset detected/i)).toBeInTheDocument();

    // Manually override detected type to Image -> displays ONLY Image pipeline card
    fireEvent.change(screen.getByLabelText('Dataset Type'), { target: { value: 'image' } });

    expect(screen.getByTestId('pipeline-card-image')).toBeInTheDocument();
    expect(screen.getByText('Image Data Quality Pipeline')).toBeInTheDocument();
    expect(screen.queryByText('Multimodal Data Quality Pipeline')).not.toBeInTheDocument();
    expect(screen.getByText('Image Quality Agent')).toBeInTheDocument();
    expect(screen.getByText('Manual Selection')).toBeInTheDocument();
  });

  it('shows ONLY Audio Data Quality Pipeline when detected type is audio', async () => {
    mockGetStatus.mockResolvedValue(
      makeClassification({
        detectedType: 'audio',
        supportedTypes: ['audio'],
        filename: 'speech_clips.zip',
        fileType: 'zip',
        signals: { audio_count: 15, formats: ['WAV', 'MP3'] },
        reason: 'Audio dataset containing 15 audio file(s) across 2 folder(s) (MP3, WAV).',
      })
    );

    renderClassifyPage();

    await waitFor(() => {
      expect(screen.getByTestId('pipeline-card-audio')).toBeInTheDocument();
    });
    expect(screen.getByText('Audio Data Quality Pipeline')).toBeInTheDocument();
    expect(screen.queryByText('Tabular Data Quality Pipeline')).not.toBeInTheDocument();
    expect(screen.queryByText('Text Data Quality Pipeline')).not.toBeInTheDocument();
    expect(screen.queryByText('Image Data Quality Pipeline')).not.toBeInTheDocument();
    expect(screen.queryByText('Multimodal Data Quality Pipeline')).not.toBeInTheDocument();
    expect(screen.getByText('Audio Quality Detection Agent')).toBeInTheDocument();
    expect(screen.getByText(/Audio Files: 15/i)).toBeInTheDocument();
    expect(screen.getByText(/96%/)).toBeInTheDocument();
    expect(screen.getByText(/Audio dataset containing 15 audio file/i)).toBeInTheDocument();
  });

  it('shows ONLY Multimodal Data Quality Pipeline for audio-multimodal and allows manual switch to audio', async () => {
    mockGetStatus.mockResolvedValue(
      makeClassification({
        detectedType: 'multimodal',
        supportedTypes: ['multimodal', 'audio'],
        filename: 'audio_transcripts.csv',
        fileType: 'csv',
        signals: { audio_count: 8, formats: ['URL'], is_url_dataset: true },
        reason: 'Multimodal audio URL dataset detected: audio URL column paired with transcript.',
      })
    );

    renderClassifyPage();

    await waitFor(() => {
      expect(screen.getByTestId('pipeline-card-multimodal')).toBeInTheDocument();
    });
    expect(screen.getByText('Multimodal Data Quality Pipeline')).toBeInTheDocument();
    expect(screen.queryByText('Audio Data Quality Pipeline')).not.toBeInTheDocument();
    expect(screen.queryByText('Image Data Quality Pipeline')).not.toBeInTheDocument();

    fireEvent.change(screen.getByLabelText('Dataset Type'), { target: { value: 'audio' } });
    expect(screen.getByTestId('pipeline-card-audio')).toBeInTheDocument();
    expect(screen.getByText('Audio Data Quality Pipeline')).toBeInTheDocument();
    expect(screen.queryByText('Multimodal Data Quality Pipeline')).not.toBeInTheDocument();
    expect(screen.getByText('Manual Selection')).toBeInTheDocument();
  });
});

describe('DatasetClassifyPage conversational pipeline display', () => {
  it('shows ONLY Conversational Data Quality Pipeline when detected type is conversational', async () => {
    mockGetStatus.mockResolvedValue({
      ...makeClassification({
        detectedType: 'conversational',
        supportedTypes: ['conversational', 'tabular', 'text'],
        filename: 'chats.csv',
        signals: {
          conversation_schema: {
            conversation_column: 'conversation_id',
            turn_column: 'turn_number',
            speaker_column: 'speaker_role',
            message_column: 'message',
            timestamp_column: 'timestamp',
          },
        },
      }),
      available_columns: ['conversation_id', 'turn_number', 'speaker_role', 'message', 'timestamp'],
    });

    renderClassifyPage();

    await waitFor(() => {
      expect(screen.getByTestId('pipeline-card-conversational')).toBeInTheDocument();
    });
    expect(screen.getByText('Conversational Data Quality Pipeline')).toBeInTheDocument();
    expect(screen.queryByText('Text Data Quality Pipeline')).not.toBeInTheDocument();
    expect(screen.getByText('Conversation Structure Agent')).toBeInTheDocument();
    expect(screen.getByText(/Configure Conversational Schema Mapping/i)).toBeInTheDocument();
  });
});

describe('DatasetClassifyPage CSV delimiter detection & manual selection', () => {
  beforeEach(() => {
    vi.clearAllMocks();
  });

  it('displays detected semicolon delimiter and passes selected delimiter on confirm', async () => {
    mockGetStatus.mockResolvedValue({
      ...makeClassification({
        detectedType: 'tabular',
        supportedTypes: ['tabular', 'text'],
        filename: 'bank-full.csv',
        fileType: 'csv',
      }),
      csv_delimiter: ';',
      csv_delimiter_label: 'Semicolon (;)',
      delimiter_ambiguous: false,
      delimiter_candidates: [';', ','],
      available_columns: ['age', 'job', 'marital', 'education', 'y'],
    });
    mockConfirm.mockResolvedValue({
      confirmed_type: 'tabular',
      selected_agents: ['missing_value'],
      preview_path: '/datasets/1',
    });

    renderClassifyPage();

    await waitFor(() => {
      expect(screen.getByTestId('csv-delimiter-control')).toBeInTheDocument();
    });
    expect(screen.getAllByText(/Semicolon \(;\)/i).length).toBeGreaterThanOrEqual(1);
    const select = screen.getByLabelText('CSV Delimiter');
    expect(select.value).toBe(';');

    fireEvent.click(screen.getByRole('button', { name: /Confirm & Preview Dataset/i }));
    await waitFor(() => {
      expect(mockConfirm).toHaveBeenCalledWith(
        'pend-123',
        expect.objectContaining({
          confirmed_type: 'tabular',
          selected_delimiter: ';',
        })
      );
    });
  });

  it('shows ambiguous delimiter prompt, disables confirm until chosen, and re-previews on manual selection', async () => {
    mockGetStatus.mockResolvedValue({
      ...makeClassification({
        detectedType: 'tabular',
        supportedTypes: ['tabular', 'text'],
        filename: 'ambiguous.csv',
        fileType: 'csv',
      }),
      csv_delimiter: ';',
      csv_delimiter_label: 'Semicolon (;)',
      delimiter_ambiguous: true,
      delimiter_candidates: [';', '|'],
      available_columns: ['a;b|c'],
    });

    mockPreviewDelimiter.mockResolvedValue({
      ...makeClassification({
        detectedType: 'tabular',
        supportedTypes: ['tabular', 'text'],
        filename: 'ambiguous.csv',
        fileType: 'csv',
      }),
      csv_delimiter: '|',
      csv_delimiter_label: 'Pipe (|)',
      delimiter_ambiguous: false,
      delimiter_candidates: ['|', ';'],
      available_columns: ['col_a', 'col_b'],
    });

    renderClassifyPage();

    await waitFor(() => {
      expect(screen.getByTestId('ambiguous-delimiter-banner')).toBeInTheDocument();
    });

    const confirmBtn = screen.getByRole('button', { name: /Confirm & Preview Dataset/i });
    expect(confirmBtn).toBeDisabled();

    fireEvent.change(screen.getByLabelText('CSV Delimiter'), { target: { value: '|' } });

    await waitFor(() => {
      expect(mockPreviewDelimiter).toHaveBeenCalledWith('pend-123', '|');
    });

    await waitFor(() => {
      expect(screen.queryByTestId('ambiguous-delimiter-banner')).not.toBeInTheDocument();
      expect(confirmBtn).not.toBeDisabled();
    });
  });

  it('never displays Comma when csv_delimiter is null and reparses 1-column ambiguous state to 17-column tabular on manual semicolon selection', async () => {
    mockGetStatus.mockResolvedValue({
      ...makeClassification({
        detectedType: 'ambiguous',
        supportedTypes: ['tabular', 'text'],
        filename: 'bank-full.csv',
        fileType: 'csv',
        signals: { total_columns: 1, numeric_like_columns: [], free_text_columns: [] },
      }),
      csv_delimiter: null,
      csv_delimiter_label: null,
      delimiter_ambiguous: false,
      available_columns: ['age;"job";"marital";"y"'],
      sample_preview: [{ 'age;"job";"marital";"y"': '58;"management";"married";"no"' }],
    });

    mockPreviewDelimiter.mockResolvedValue({
      ...makeClassification({
        detectedType: 'tabular',
        supportedTypes: ['tabular', 'text'],
        filename: 'bank-full.csv',
        fileType: 'csv',
        signals: { total_columns: 17, numeric_like_columns: ['age'], free_text_columns: [] },
      }),
      csv_delimiter: ';',
      csv_delimiter_label: 'Semicolon (;)',
      delimiter_ambiguous: false,
      available_columns: ['age', 'job', 'marital', 'y'],
      sample_preview: [{ age: '58', job: 'management', marital: 'married', y: 'no' }],
    });

    renderClassifyPage();

    await waitFor(() => {
      expect(screen.getByTestId('csv-delimiter-control')).toBeInTheDocument();
    });

    const delimSelect = screen.getByLabelText('CSV Delimiter');
    expect(delimSelect.value).toBe('');
    expect(screen.getByText('Select delimiter...')).toBeInTheDocument();

    fireEvent.change(delimSelect, { target: { value: ';' } });

    await waitFor(() => {
      expect(mockPreviewDelimiter).toHaveBeenCalledWith('pend-123', ';');
    });

    await waitFor(() => {
      expect(screen.getByTestId('pipeline-card-tabular')).toBeInTheDocument();
      expect(screen.getByText('Columns: 4')).toBeInTheDocument();
      expect(screen.getByText('management')).toBeInTheDocument();
    });
  });

  it('displays missing and unmatched audio validation warnings and Audio Reference Column selector', async () => {
    mockGetStatus.mockResolvedValue({
      ...makeClassification({
        detectedType: 'audio',
        supportedTypes: ['audio', 'multimodal'],
        filename: 'speech_bundle.bundle',
        fileType: 'bundle',
        signals: {
          audio_count: 3,
          formats: ['WAV', 'MP3'],
          metadata_file: 'metadata.csv',
          sample_matched_audio: 2,
          missing_audio_count: 1,
          missing_audio_files: ['missing_utt.wav'],
          unmatched_audio_count: 1,
          unmatched_audio_files: ['extra_clip.mp3'],
        },
        reason: 'Audio dataset detected: 3 audio file(s) indexed by metadata.csv.',
      }),
      available_columns: ['id', 'filename', 'duration_seconds'],
      recommended_audio_column: 'filename',
    });

    renderClassifyPage();

    await waitFor(() => {
      expect(screen.getByTestId('audio-alignment-warning')).toBeInTheDocument();
    });
    expect(screen.getByText(/missing_utt\.wav/i)).toBeInTheDocument();
    expect(screen.getByText(/extra_clip\.mp3/i)).toBeInTheDocument();
    expect(screen.getByText('Select Audio Reference Column')).toBeInTheDocument();
  });
});
