import { describe, expect, it, vi } from 'vitest';
import { fireEvent, render, screen } from '@testing-library/react';
import DuplicateReviewPanel from '../DuplicateReviewPanel';

describe('DuplicateReviewPanel group vs row counts & validation sync', () => {
  it('separates duplicate groups from duplicate rows and reflects 0 remaining when cleaned validation is clean', () => {
    const appliedSuggestions = [
      {
        id: 1,
        issue_category: 'duplicate',
        status: 'applied',
        action_type: 'keep_one_remove_duplicates',
        strategy: 'Keep canonical record & remove redundant copies',
        explanation: 'Rows 10, 35, 38 are identical.',
        evidence: {
          group_id: 'EXACT-001',
          duplicate_type: 'exact_duplicate',
          row_numbers: [10, 35, 38],
          primary_row: 10,
          similarity_score: 1.0,
          records: [],
        },
      },
      {
        id: 2,
        issue_category: 'duplicate',
        status: 'applied',
        action_type: 'keep_one_remove_duplicates',
        strategy: 'Keep canonical record & remove redundant copies',
        explanation: 'Rows 102, 143 are identical.',
        evidence: {
          group_id: 'EXACT-002',
          duplicate_type: 'exact_duplicate',
          row_numbers: [102, 143],
          primary_row: 102,
          similarity_score: 1.0,
          records: [],
        },
      },
    ];

    const validationReport = {
      dataset_version: 'v2 (Cleaned)',
      duplicate_validation: {
        remaining_duplicate_groups: 0,
        remaining_unresolved_groups: 0,
        remaining_exact_duplicate_groups: 0,
        remaining_exact_duplicate_rows: 0,
        remaining_key_duplicate_groups: 0,
        remaining_near_duplicate_groups: 0,
        remaining_composite_duplicate_groups: 0,
        resolved_duplicate_groups: 2,
        resolved_duplicate_rows: 3,
        kept_duplicate_groups: 0,
        dismissed_duplicate_groups: 0,
        unresolved_duplicate_groups: [],
      },
    };

    render(
      <DuplicateReviewPanel
        suggestions={appliedSuggestions}
        duplicateOverview={{
          exact_duplicate_count: 0,
          exact_duplicate_groups: 0,
          key_duplicate_count: 0,
          near_duplicate_count: 0,
          composite_duplicate_count: 0,
          available_columns: ['sepal_length', 'species'],
        }}
        latestValidationReport={validationReport}
        latestCleanedExportId={41}
      />
    );

    expect(screen.getByText('Unresolved Duplicate Groups')).toBeInTheDocument();
    expect(screen.getByText('Exact Duplicate Groups')).toBeInTheDocument();
    expect(screen.getByTestId('duplicate-validation-sync')).toBeInTheDocument();
    expect(screen.getByText(/0 redundant row\(s\) • 2 resolved \(3 rows\)/i)).toBeInTheDocument();
    expect(screen.getByText(/Remaining on Cleaned Dataset:/i)).toBeInTheDocument();
    expect(screen.getByText(/0 exact duplicate row\(s\)/i)).toBeInTheDocument();
  });

  it('displays unresolved cleaned-dataset duplicate groups when validation detects remaining duplicates without pending cards', () => {
    const mockReanalyze = vi.fn();

    render(
      <DuplicateReviewPanel
        suggestions={[
          {
            id: 10,
            issue_category: 'duplicate',
            status: 'applied',
            action_type: 'keep_one_remove_duplicates',
            strategy: 'Keep canonical',
            explanation: 'Resolved old dup.',
            evidence: {
              group_id: 'EXACT-001',
              duplicate_type: 'exact_duplicate',
              row_numbers: [1, 2],
              primary_row: 1,
              similarity_score: 1.0,
              records: [],
            },
          },
        ]}
        duplicateOverview={{ available_columns: ['id', 'name'] }}
        latestCleanedExportId={55}
        onReanalyzeCleaned={mockReanalyze}
        latestValidationReport={{
          dataset_version: 'v2 (Cleaned)',
          duplicate_validation: {
            remaining_duplicate_groups: 1,
            remaining_unresolved_groups: 1,
            remaining_exact_duplicate_groups: 1,
            remaining_exact_duplicate_rows: 2,
            remaining_key_duplicate_groups: 0,
            remaining_near_duplicate_groups: 0,
            remaining_composite_duplicate_groups: 0,
            resolved_duplicate_groups: 1,
            resolved_duplicate_rows: 1,
            kept_duplicate_groups: 0,
            dismissed_duplicate_groups: 0,
            unresolved_duplicate_groups: [
              {
                group_id: 'EXACT-001',
                duplicate_type: 'exact_duplicate',
                row_numbers: [4, 7, 9],
                reason: 'Rows 4, 7, 9 are identical after cell edits.',
              },
            ],
          },
        }}
      />
    );

    expect(screen.getByText(/Unresolved Duplicates Remaining in Cleaned Dataset \(1 group\(s\)\)/i)).toBeInTheDocument();
    expect(screen.getByText(/Rows: 4, 7, 9 \(2 redundant row\(s\)\)/i)).toBeInTheDocument();

    fireEvent.click(screen.getByRole('button', { name: /Re-analyze Cleaned Dataset/i }));
    expect(mockReanalyze).toHaveBeenCalledWith(55);
  });
});
