import { describe, expect, it, vi, beforeEach } from 'vitest';
import { fireEvent, render, screen, waitFor } from '@testing-library/react';
import { MemoryRouter } from 'react-router-dom';
import DatasetUploadPage from '../DatasetUploadPage';

const mockNavigate = vi.fn();
const mockToastError = vi.fn();
const mockToastSuccess = vi.fn();
const mockUploadUnifiedDataset = vi.fn();

vi.mock('react-router-dom', async () => {
  const actual = await vi.importActual('react-router-dom');
  return {
    ...actual,
    useNavigate: () => mockNavigate,
  };
});

vi.mock('../../components/layout/DashboardLayout', () => ({
  default: ({ children }) => <div data-testid="dashboard-layout">{children}</div>,
}));

vi.mock('../../components/common/MotionPrimitives', () => ({
  PageTransition: ({ children, className }) => <div className={className}>{children}</div>,
  MotionButton: ({ children, ...props }) => <button {...props}>{children}</button>,
}));

vi.mock('../../context/ToastContext', () => ({
  useToast: () => ({
    success: (...args) => mockToastSuccess(...args),
    error: (...args) => mockToastError(...args),
    info: vi.fn(),
  }),
}));

vi.mock('../../services/datasetService', () => ({
  uploadUnifiedDataset: (...args) => mockUploadUnifiedDataset(...args),
}));

function renderUploadPage() {
  return render(
    <MemoryRouter>
      <DatasetUploadPage />
    </MemoryRouter>
  );
}

describe('DatasetUploadPage - Multi-Audio & Metadata CSV Upload', () => {
  beforeEach(() => {
    vi.clearAllMocks();
  });

  it('accepts multiple audio formats (.wav, .mp3, .flac, .ogg) together with metadata CSV and uploads them', async () => {
    mockUploadUnifiedDataset.mockResolvedValue({
      pending_id: 'pend-speech-1',
      status: 'completed',
      detected_type: 'audio',
    });

    const { container } = renderUploadPage();
    const fileInputs = container.querySelectorAll('input[type="file"]');
    const primaryInput = fileInputs[0];

    expect(primaryInput.getAttribute('accept')).toContain('.wav');
    expect(primaryInput.getAttribute('accept')).toContain('.mp3');
    expect(primaryInput.getAttribute('accept')).toContain('.flac');
    expect(primaryInput.getAttribute('accept')).toContain('.ogg');
    expect(primaryInput.getAttribute('accept')).toContain('.csv');

    const wavFile = new File([new Uint8Array([1, 2, 3, 4])], 'clip1.wav', { type: 'audio/wav' });
    const mp3File = new File([new Uint8Array([1, 2, 3, 4])], 'clip2.mp3', { type: 'audio/mpeg' });
    const flacFile = new File([new Uint8Array([1, 2, 3, 4])], 'clip3.flac', { type: 'audio/flac' });
    const oggFile = new File([new Uint8Array([1, 2, 3, 4])], 'clip4.ogg', { type: 'audio/ogg' });
    const csvFile = new File(['id,audio_path\n1,clip1.wav\n'], 'metadata.csv', { type: 'text/csv' });

    fireEvent.change(primaryInput, {
      target: { files: [wavFile, mp3File, flacFile, oggFile, csvFile] },
    });

    await waitFor(() => {
      expect(screen.getByText(/5 file\(s\)/i)).toBeInTheDocument();
    });
    expect(screen.getByText(/4 audio \+ metadata/i)).toBeInTheDocument();
    expect(screen.getByText('clip1.wav')).toBeInTheDocument();
    expect(screen.getByText('metadata.csv')).toBeInTheDocument();

    fireEvent.click(screen.getByRole('button', { name: /Upload & Classify/i }));

    await waitFor(() => {
      expect(mockUploadUnifiedDataset).toHaveBeenCalledTimes(1);
    });
    const uploadedList = mockUploadUnifiedDataset.mock.calls[0][0];
    expect(uploadedList.map((f) => f.name)).toEqual([
      'clip1.wav',
      'clip2.mp3',
      'clip3.flac',
      'clip4.ogg',
      'metadata.csv',
    ]);
    expect(mockNavigate).toHaveBeenCalledWith(
      '/datasets/classify/pend-speech-1',
      expect.anything()
    );
  });

  it('allows incrementally adding metadata CSV after selecting audio files', async () => {
    const { container } = renderUploadPage();
    const fileInputs = container.querySelectorAll('input[type="file"]');
    const primaryInput = fileInputs[0];
    const addMoreInput = fileInputs[2];

    const wavFile = new File([new Uint8Array([1, 2, 3])], 'utt1.wav', { type: 'audio/wav' });
    fireEvent.change(primaryInput, { target: { files: [wavFile] } });

    await waitFor(() => {
      expect(screen.getByText(/1 file\(s\)/i)).toBeInTheDocument();
    });

    const csvFile = new File(['id,filename\n1,utt1.wav\n'], 'metadata.csv', { type: 'text/csv' });
    fireEvent.change(addMoreInput, { target: { files: [csvFile] } });

    await waitFor(() => {
      expect(screen.getByText(/2 file\(s\)/i)).toBeInTheDocument();
    });
    expect(screen.getByText(/1 audio \+ metadata/i)).toBeInTheDocument();
  });

  it('shows clear validation error for unsupported file formats', async () => {
    const { container } = renderUploadPage();
    const primaryInput = container.querySelectorAll('input[type="file"]')[0];

    const badFile = new File(['oops'], 'archive.exe', { type: 'application/octet-stream' });
    fireEvent.change(primaryInput, { target: { files: [badFile] } });

    await waitFor(() => {
      expect(screen.getByText(/Unsupported format '\.exe'/i)).toBeInTheDocument();
    });
    expect(mockToastError).toHaveBeenCalled();
  });
});
