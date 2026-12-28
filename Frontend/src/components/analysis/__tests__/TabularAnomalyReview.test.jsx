import { describe, expect, it, vi, beforeEach } from 'vitest';
import { fireEvent, render, screen, waitFor } from '@testing-library/react';
import { MemoryRouter, Route, Routes } from 'react-router-dom';
import AnomaliesTabPanel from '../AnomaliesTabPanel';
import InvalidValuesTabPanel from '../InvalidValuesTabPanel';
import PostCorrectionValidationCard from '../PostCorrectionValidationCard';
import AnalysisDashboardPage from '../../../pages/AnalysisDashboardPage';
import * as analysisService from '../../../services/analysisService';
import * as datasetService from '../../../services/datasetService';

const mockToast = {
  success: vi.fn(),
  error: vi.fn(),
  info: vi.fn(),
};

vi.mock('../../../context/ToastContext', () => ({
  useToast: () => mockToast,
}));

vi.mock('../../../components/layout/DashboardLayout', () => ({
  default: ({ children }) => <div>{children}</div>,
}));

vi.mock('../../../services/analysisService', () => ({
  startDatasetAnalysis: vi.fn(),
  listDatasetAnalyses: vi.fn(),
  getAnalysisStatus: vi.fn(),
  getAnalysisResults: vi.fn(),
  decideCorrectionSuggestion: vi.fn(),
  bulkDecideSuggestions: vi.fn(),
  applyApprovedCorrections: vi.fn(),
  downloadCleanedDataset: vi.fn(),
  reanalyzeCleanedDataset: vi.fn(),
  changeMissingValueMethod: vi.fn(),
  setDuplicateGroupAction: vi.fn(),
  rescanDuplicates: vi.fn(),
  rescanAnomalies: vi.fn(),
  setAnomalyAction: vi.fn(),
  applyAnomalyCorrection: vi.fn(),
  bulkAnomalyAction: vi.fn(),
  setInvalidValueAction: vi.fn(),
  rescanInvalidValues: vi.fn(),
}));

vi.mock('../../../services/datasetService', () => ({
  getDatasetDetail: vi.fn(),
}));

describe('Tabular Anomaly Review & Post-Correction Validation UI', () => {
  beforeEach(() => {
    vi.clearAllMocks();
  });

  it('renders Verified Legitimate distinctly from Dismissed Alert and invokes verify, dismiss, propose, approve, apply actions', async () => {
    const onAnomalyAction = vi.fn().mockResolvedValue({ message: 'Updated' });
    const onApplyAnomalyCorrection = vi.fn().mockResolvedValue({ message: 'Applied' });

    const suggestions = [
      {
        id: 1,
        issue_category: 'statistical_anomaly',
        target_column: 'age',
        row_number: 11,
        action_type: 'manual_review',
        original_value: '140',
        proposed_value: 'Verified legitimate (keep original)',
        status: 'verified',
        review_status: 'verified_legitimate',
        explanation: 'High age outlier',
        evidence: {
          selected_method: 'Modified Z-Score',
          reference_values: { anomaly_score: 9.2, robust_z_score: 9.2, reference_median: 29, q1: 28, q3: 30 },
        },
      },
      {
        id: 2,
        issue_category: 'statistical_anomaly',
        target_column: 'salary',
        row_number: 12,
        action_type: 'manual_review',
        original_value: '420000',
        proposed_value: 'Dismissed (false positive)',
        status: 'dismissed',
        review_status: 'dismissed',
        explanation: 'High salary outlier',
        evidence: {
          selected_method: 'IQR',
          reference_values: { anomaly_score: 4.5, robust_z_score: 4.5, reference_median: 51000, q1: 50000, q3: 52000 },
        },
      },
      {
        id: 3,
        issue_category: 'statistical_anomaly',
        target_column: 'bonus',
        row_number: 13,
        action_type: 'manual_review',
        original_value: '95000',
        proposed_value: 'Manual review required (no auto-replace)',
        status: 'pending',
        review_status: 'pending',
        explanation: 'Bonus outlier',
        evidence: {
          selected_method: 'Isolation Forest',
          reference_values: { anomaly_score: -0.25, robust_z_score: 8.1, reference_median: 2050, q1: 2000, q3: 2100 },
        },
      },
    ];

    render(
      <AnomaliesTabPanel
        suggestions={suggestions}
        onAnomalyAction={onAnomalyAction}
        onApplyAnomalyCorrection={onApplyAnomalyCorrection}
      />
    );

    expect(screen.getAllByText('Verified Legitimate').length).toBeGreaterThanOrEqual(2);
    expect(screen.getByText('Dismissed Alert (False Positive)')).toBeInTheDocument();

    // Pending card allows Verify & Keep Value, Dismiss Alert, and Propose Correction
    const verifyBtns = screen.getAllByRole('button', { name: /Verify & Keep Value/i });
    fireEvent.click(verifyBtns[2]);
    await waitFor(() => expect(onAnomalyAction).toHaveBeenCalledWith(3, 'verify_keep', null));

    const dismissBtns = screen.getAllByRole('button', { name: /Dismiss Alert/i });
    fireEvent.click(dismissBtns[2]);
    await waitFor(() => expect(onAnomalyAction).toHaveBeenCalledWith(3, 'dismiss', null));

    const proposeBtns = screen.getAllByRole('button', { name: /Propose Correction/i });
    fireEvent.click(proposeBtns[2]);
    const input = screen.getByPlaceholderText('Enter replacement value...');
    fireEvent.change(input, { target: { value: '2050' } });
    fireEvent.click(screen.getByRole('button', { name: /Save Proposal/i }));
    await waitFor(() => expect(onAnomalyAction).toHaveBeenCalledWith(3, 'propose_correction', '2050'));
  });

  it('distinguishes confirmed remaining, verified legitimate, dismissed alerts, newly discovered, and applied corrections in PostCorrectionValidationCard', () => {
    render(
      <PostCorrectionValidationCard
        cleanedExport={{
          id: 9,
          filename: 'cleaned_v2_test.csv',
          total_rows: 13,
          file_size: 1024,
          applied_corrections_count: 1,
          created_at: '2026-12-27T10:00:00Z',
          validation_report: {
            dataset_version: 'v2 (Cleaned)',
            corrections_approved: 1,
            corrections_applied: 1,
            issues_resolved_count: 1,
            issues_remaining_count: 0,
            confirmed_issues_remaining_count: 0,
            verified_legitimate_count: 1,
            dismissed_alerts_count: 1,
            newly_discovered_count: 0,
            before_score: { overall_score: 72.5 },
            updated_score: {
              overall_score: 94.0,
              completeness_score: 100.0,
              uniqueness_score: 100.0,
              validity_score: 76.0,
              consistency_score: 100.0,
            },
            issues_resolved: [{ title: 'bonus typo resolved', column_name: 'bonus' }],
            issues_remaining: [],
            verified_legitimate: [{ column_name: 'age', row_number: 11, observed_value: '140' }],
            dismissed_alerts: [{ column_name: 'salary', row_number: 12, observed_value: '420000' }],
            newly_discovered_issues: [],
          },
        }}
        onDownloadCleaned={vi.fn()}
      />
    );

    expect(screen.getByText('Confirmed Issues Remaining')).toBeInTheDocument();
    expect(screen.getByText(/Verified Legitimate Anomalies \(1\)/i)).toBeInTheDocument();
    expect(screen.getByText(/Dismissed Alerts \(1\)/i)).toBeInTheDocument();
    expect(screen.getByText(/age \(Row 11\): 140/i)).toBeInTheDocument();
    expect(screen.getByText(/salary \(Row 12\): 420000/i)).toBeInTheDocument();
    expect(screen.getByText(/not counted as confirmed valid values/i)).toBeInTheDocument();
  });

  it('displays Apply Changes button with accurate counts, disables when nothing is applicable, and enables for approved or unreflected reviews', async () => {
    const onApplyChanges = vi.fn().mockResolvedValue({ message: 'Applied' });

    const basePending = [
      {
        id: 10,
        issue_category: 'statistical_anomaly',
        target_column: 'bonus',
        row_number: 5,
        action_type: 'replace_value',
        original_value: '95000',
        proposed_value: '2050',
        status: 'correction_proposed',
        explanation: 'Needs approval first',
        evidence: { selected_method: 'IQR', reference_values: {} },
      },
    ];

    const { rerender } = render(
      <AnomaliesTabPanel
        suggestions={basePending}
        cleanedExports={[]}
        onApplyChanges={onApplyChanges}
      />
    );

    const disabledBtn = screen.getByRole('button', { name: /^Apply Changes$/i });
    expect(disabledBtn).toBeDisabled();
    expect(screen.getByText('0 Approved')).toBeInTheDocument();
    expect(screen.getByText('1 Proposed (Needs Approval)')).toBeInTheDocument();

    // Approved + Verified + Dismissed -> button enabled with approved count
    rerender(
      <AnomaliesTabPanel
        suggestions={[
          { ...basePending[0], status: 'approved' },
          {
            id: 11,
            issue_category: 'statistical_anomaly',
            target_column: 'age',
            row_number: 11,
            action_type: 'manual_review',
            original_value: '140',
            status: 'verified',
            review_status: 'verified_legitimate',
            explanation: 'Verified',
            evidence: { selected_method: 'Modified Z-Score', reference_values: {} },
          },
          {
            id: 12,
            issue_category: 'statistical_anomaly',
            target_column: 'salary',
            row_number: 12,
            action_type: 'manual_review',
            original_value: '420000',
            status: 'dismissed',
            review_status: 'dismissed',
            explanation: 'Dismissed',
            evidence: { selected_method: 'IQR', reference_values: {} },
          },
        ]}
        cleanedExports={[]}
        onApplyChanges={onApplyChanges}
      />
    );

    expect(screen.getByText('1 Approved')).toBeInTheDocument();
    expect(screen.getByText('1 Verified')).toBeInTheDocument();
    expect(screen.getByText('1 Dismissed')).toBeInTheDocument();

    const applyBtn = screen.getByRole('button', { name: /Apply Changes \(1 Approved\)/i });
    expect(applyBtn).toBeEnabled();
    fireEvent.click(applyBtn);
    await waitFor(() => expect(onApplyChanges).toHaveBeenCalledTimes(1));

    // Once applied and cleaned export reflects verified + dismissed with 0 approved left -> disabled again
    rerender(
      <AnomaliesTabPanel
        suggestions={[
          { ...basePending[0], status: 'applied' },
          {
            id: 11,
            issue_category: 'statistical_anomaly',
            target_column: 'age',
            row_number: 11,
            action_type: 'manual_review',
            original_value: '140',
            status: 'verified',
            review_status: 'verified_legitimate',
            explanation: 'Verified',
            evidence: { selected_method: 'Modified Z-Score', reference_values: {} },
          },
          {
            id: 12,
            issue_category: 'statistical_anomaly',
            target_column: 'salary',
            row_number: 12,
            action_type: 'manual_review',
            original_value: '420000',
            status: 'dismissed',
            review_status: 'dismissed',
            explanation: 'Dismissed',
            evidence: { selected_method: 'IQR', reference_values: {} },
          },
        ]}
        cleanedExports={[
          {
            id: 1,
            filename: 'cleaned_v2_test.csv',
            total_rows: 13,
            file_size: 512,
            applied_corrections_count: 1,
            created_at: '2026-12-27T12:00:00Z',
            validation_report: {
              verified_legitimate: [{ column_name: 'age', row_number: 11, observed_value: '140' }],
              dismissed_alerts: [{ column_name: 'salary', row_number: 12, observed_value: '420000' }],
              issues_remaining: [],
              issues_resolved: [{ title: 'bonus', column_name: 'bonus' }],
              newly_discovered_issues: [],
            },
          },
        ]}
        onApplyChanges={onApplyChanges}
      />
    );

    expect(screen.getByRole('button', { name: /^Apply Changes$/i })).toBeDisabled();
  });

  it('integrates Apply Changes in AnalysisDashboardPage Anomalies tab and refreshes cleaned export, quality score, and validation report', async () => {
    const initialSuggestions = [
      {
        id: 101,
        issue_category: 'statistical_anomaly',
        target_column: 'age',
        row_number: 11,
        action_type: 'manual_review',
        original_value: '140',
        proposed_value: 'Verified legitimate (keep original)',
        status: 'verified',
        review_status: 'verified_legitimate',
        explanation: 'High age',
        evidence: { selected_method: 'Modified Z-Score', reference_values: {} },
      },
      {
        id: 102,
        issue_category: 'statistical_anomaly',
        target_column: 'salary',
        row_number: 12,
        action_type: 'manual_review',
        original_value: '420000',
        proposed_value: 'Dismissed (false positive)',
        status: 'dismissed',
        review_status: 'dismissed',
        explanation: 'High salary',
        evidence: { selected_method: 'IQR', reference_values: {} },
      },
      {
        id: 103,
        issue_category: 'statistical_anomaly',
        target_column: 'bonus',
        row_number: 13,
        action_type: 'replace_value',
        original_value: '95000',
        proposed_value: '2050',
        status: 'approved',
        review_status: 'approved',
        explanation: 'Bonus typo',
        evidence: { selected_method: 'IQR', reference_values: {} },
      },
    ];

    const refreshedResults = {
      run: {
        id: 10,
        dataset_id: 1,
        status: 'completed',
        dataset_version: 'v1 (Original)',
        run_mode: 'initial_analysis',
        total_issues: 0,
        affected_rows: 0,
        agent_states: {},
        completed_at: '2026-12-27T12:00:00Z',
      },
      dataset_filename: 'employees.csv',
      dataset_rows: 13,
      dataset_columns: 3,
      quality_score: {
        overall_score: 92.5,
        completeness_score: 100.0,
        uniqueness_score: 100.0,
        validity_score: 70.0,
        consistency_score: 100.0,
        severity_breakdown: {},
        formula_notes: 'Updated score',
      },
      findings: [],
      suggestions: [
        initialSuggestions[0],
        initialSuggestions[1],
        { ...initialSuggestions[2], status: 'applied', review_status: 'applied' },
      ],
      summary_report: { anomaly_overview: {}, anomaly_model_config: {}, column_quality: [] },
      cleaned_exports: [
        {
          id: 77,
          filename: 'cleaned_v2_employees.csv',
          total_rows: 13,
          file_size: 800,
          applied_corrections_count: 1,
          created_at: '2026-12-27T12:05:00Z',
          validation_report: {
            dataset_version: 'v2 (Cleaned)',
            corrections_approved: 1,
            corrections_applied: 1,
            issues_resolved_count: 1,
            issues_remaining_count: 0,
            confirmed_issues_remaining_count: 0,
            verified_legitimate_count: 1,
            dismissed_alerts_count: 1,
            newly_discovered_count: 0,
            before_score: { overall_score: 68.0 },
            updated_score: {
              overall_score: 92.5,
              completeness_score: 100.0,
              uniqueness_score: 100.0,
              validity_score: 70.0,
              consistency_score: 100.0,
            },
            issues_resolved: [{ title: 'bonus typo resolved', column_name: 'bonus' }],
            issues_remaining: [],
            verified_legitimate: [{ column_name: 'age', row_number: 11, observed_value: '140' }],
            dismissed_alerts: [{ column_name: 'salary', row_number: 12, observed_value: '420000' }],
            newly_discovered_issues: [],
          },
        },
      ],
    };

    datasetService.getDatasetDetail.mockResolvedValue({ id: 1, filename: 'employees.csv' });
    analysisService.listDatasetAnalyses.mockResolvedValue([{ id: 10 }]);
    analysisService.getAnalysisStatus.mockResolvedValue({
      run_id: 10,
      dataset_id: 1,
      status: 'completed',
      current_stage: 'completed',
      agent_states: {},
    });
    analysisService.getAnalysisResults
      .mockResolvedValueOnce({
        ...refreshedResults,
        run: { ...refreshedResults.run, total_issues: 1 },
        quality_score: { ...refreshedResults.quality_score, overall_score: 68.0 },
        suggestions: initialSuggestions,
        cleaned_exports: [],
      })
      .mockResolvedValueOnce(refreshedResults);
    analysisService.applyApprovedCorrections.mockResolvedValue({
      message: "Applied 1 approved correction(s) to 'cleaned_v2_employees.csv'.",
      cleaned_export: refreshedResults.cleaned_exports[0],
    });

    render(
      <MemoryRouter initialEntries={['/datasets/1/analysis']}>
        <Routes>
          <Route path="/datasets/:id/analysis" element={<AnalysisDashboardPage />} />
        </Routes>
      </MemoryRouter>
    );

    const anomTabBtn = await screen.findByRole('button', { name: /Anomalies \(1\)/i });
    fireEvent.click(anomTabBtn);

    const applyBtn = await screen.findByRole('button', { name: /Apply Changes \(1 Approved\)/i });
    fireEvent.click(applyBtn);

    await waitFor(() =>
      expect(analysisService.applyApprovedCorrections).toHaveBeenCalledWith(10, {
        includeAnomalyReviews: true,
      })
    );

    expect(await screen.findByText('Post-Correction Validation Report')).toBeInTheDocument();
    expect(screen.getByText('92.5')).toBeInTheDocument();
    expect(screen.getByText(/Verified Legitimate Anomalies \(1\)/i)).toBeInTheDocument();
    expect(screen.getByText(/Dismissed Alerts \(1\)/i)).toBeInTheDocument();
  });

  it('renders generalized Invalid vs Needs Review vs Anomaly vs Valid classifications without forced guesses on anomalies or uncertain findings', () => {
    const mockInvalidSuggs = [
      {
        id: 201,
        issue_category: 'confirmed_rule_violation',
        target_column: 'price',
        row_number: 2,
        action_type: 'manual_review',
        original_value: '-25',
        proposed_value: '49.99',
        status: 'pending',
        explanation: 'Price violates non-negative business rule.',
        evidence: {
          validation_category: 'business_rule',
          detection_method: 'Invalid Value Agent',
          rule_applied: 'Non-Negative Price Rule',
          expected_constraint: 'price >= 0',
          confidence: 0.92,
          reference_values: {
            finding_classification: 'invalid',
            correction_basis: 'statistical_estimation',
            correction_method: 'statistical_median',
          },
        },
      },
      {
        id: 202,
        issue_category: 'confirmed_rule_violation',
        target_column: 'region',
        row_number: 5,
        action_type: 'manual_review',
        original_value: 'Westt',
        proposed_value: "Needs human review (possible match: 'West')",
        status: 'pending',
        explanation: 'Possible spelling variant without explicit domain rule.',
        evidence: {
          validation_category: 'domain',
          detection_method: 'Invalid Value Agent',
          rule_applied: 'Uncertain Spelling Review',
          expected_constraint: "Possible variant of 'West'",
          confidence: 0.79,
          reference_values: {
            finding_classification: 'uncertain',
            uncertain: true,
            optional_estimate: 'West',
          },
        },
      },
    ];

    const mockCatAnom = [
      {
        id: 301,
        issue_category: 'statistical_anomaly',
        target_column: 'country',
        row_number: 18,
        action_type: 'manual_review',
        original_value: 'LU',
        proposed_value: 'Manual review required (no auto-replace)',
        status: 'pending',
        review_status: 'pending',
        explanation: 'Frequency Rarity flagged rare category LU (1/40).',
        evidence: {
          selected_method: 'Frequency Rarity',
          reference_values: {
            finding_classification: 'anomaly',
            anomaly_score: 0.975,
            robust_z_score: 3.04,
            core_categories: ['CA', 'UK', 'US'],
            optional_statistical_estimate: 'US',
            optional_estimate_method: 'Dominant Mode (Estimate Only)',
          },
        },
      },
    ];

    render(
      <div>
        <InvalidValuesTabPanel
          suggestions={mockInvalidSuggs}
          fallbackColumns={[
            { name: 'price', semantic_type: 'Numerical' },
            { name: 'region', semantic_type: 'Categorical' },
            { name: 'order_id', semantic_type: 'Identifier (ID)' },
          ]}
          onDecide={vi.fn()}
          onInvalidAction={vi.fn()}
        />
        <AnomaliesTabPanel suggestions={mockCatAnom} onAnomalyAction={vi.fn()} />
      </div>
    );

    expect(screen.getByText('Invalid (1)')).toBeInTheDocument();
    expect(screen.getByText('Needs Review (1)')).toBeInTheDocument();
    expect(screen.getByText(/Valid Columns: 1 \/ 3/i)).toBeInTheDocument();
    expect(screen.getByText('Needs Human Review')).toBeInTheDocument();
    expect(screen.getByText(/Optional estimate \(unverified\): West/i)).toBeInTheDocument();
    expect(screen.getByText(/Estimate: 49.99 \(Approval Req.\)/i)).toBeInTheDocument();
    expect(screen.getByText('Anomaly')).toBeInTheDocument();
    expect(screen.getAllByText(/Frequency Rarity/i).length).toBeGreaterThanOrEqual(1);
    expect(screen.getByText('CA, UK, US')).toBeInTheDocument();
    expect(screen.getByText(/Optional estimate \(not verified\):/i)).toBeInTheDocument();
  });
});
