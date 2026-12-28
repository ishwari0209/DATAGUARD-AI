import React, { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import {
  AlertCircle,
  AlertTriangle,
  ArrowRight,
  Ban,
  Check,
  CheckCircle2,
  Cpu,
  Edit3,
  Eraser,
  Eye,
  Plus,
  RefreshCw,
  ShieldAlert,
  SlidersHorizontal,
  Sparkles,
  Trash2,
  X,
} from 'lucide-react';
import {
  createCustomValidationRule,
  deleteValidationRule,
  getDatasetColumns,
  getValidationRules,
  suggestValidationRules,
  updateValidationRule,
} from '../../services/datasetService';
import { getInvalidValueEditSuggestions } from '../../services/analysisService';
import { extractApiError } from '../../services/api';
import { useToast } from '../../context/ToastContext';
import { computeCategoryCounts } from '../../utils/suggestionStatus';

const STATUS_BADGE = {
  pending: 'bg-amber-50 text-amber-700 ring-amber-200',
  correction_proposed: 'bg-indigo-50 text-indigo-800 ring-indigo-200',
  approved: 'bg-emerald-50 text-emerald-700 ring-emerald-200',
  rejected: 'bg-rose-50 text-rose-700 ring-rose-200',
  disabled: 'bg-slate-100 text-slate-600 ring-slate-200',
  applied: 'bg-[#EAF6FF] text-sky-700 ring-sky-200',
};

const TRUST_BADGE = {
  verified: {
    label: 'Verified',
    cls: 'bg-emerald-50 text-emerald-800 ring-emerald-200',
  },
  evidence_supported: {
    label: 'Evidence-Supported',
    cls: 'bg-[#EAF6FF] text-sky-800 ring-sky-200',
  },
  inferred: {
    label: 'Inferred (Needs Approval)',
    cls: 'bg-amber-50 text-amber-800 ring-amber-200',
  },
  manual: {
    label: 'Manual',
    cls: 'bg-slate-100 text-[#101828] ring-slate-200',
  },
};

const CLASSIFICATION_BADGE = {
  invalid: { label: 'Invalid', cls: 'bg-rose-50 text-rose-700 ring-rose-200' },
  uncertain: { label: 'Needs Review', cls: 'bg-amber-50 text-amber-800 ring-amber-200' },
  valid: { label: 'Valid', cls: 'bg-emerald-50 text-emerald-700 ring-emerald-200' },
};

function isUncertainInvalidSuggestion(item) {
  const ev = item?.evidence || {};
  const ref = ev.reference_values || {};
  const prop = String(item?.proposed_value || '');
  return (
    ref.finding_classification === 'uncertain' ||
    ref.uncertain === true ||
    prop.startsWith('Needs human review') ||
    prop.startsWith('Uncertain')
  );
}

const CATEGORY_BADGE = {
  range: { label: 'Range Violation', cls: 'bg-rose-50 text-rose-700 ring-rose-200' },
  data_type: { label: 'Data Type Mismatch', cls: 'bg-amber-50 text-amber-800 ring-amber-200' },
  format: { label: 'Format Invalid', cls: 'bg-indigo-50 text-indigo-800 ring-indigo-200' },
  domain: { label: 'Domain Violation', cls: 'bg-violet-50 text-violet-800 ring-violet-200' },
  business_rule: { label: 'Business Rule', cls: 'bg-rose-50 text-rose-800 ring-rose-200' },
  cross_column: { label: 'Cross-Column', cls: 'bg-sky-50 text-sky-800 ring-sky-200' },
  reference: { label: 'Reference Lookup', cls: 'bg-slate-100 text-[#101828] ring-slate-200' },
};

function formatRuleConstraint(rule) {
  const defn = rule?.rule_definition || {};
  if (rule.rule_type === 'range') {
    const lo = defn.min !== null && defn.min !== undefined ? defn.min : '-∞';
    const hi = defn.max !== null && defn.max !== undefined ? defn.max : '+∞';
    return `Range [${defn.greater_than_zero ? '> ' : ''}${lo}, ${hi}]`;
  }
  if (rule.rule_type === 'domain') {
    return `Allowed: [${(defn.allowed_values || []).join(', ')}]`;
  }
  if (rule.rule_type === 'format') {
    return defn.regex ? `Regex: ${defn.regex}` : defn.format_kind || 'Format check';
  }
  if (rule.rule_type === 'reference') {
    return `Ref list (${(defn.reference_values || []).length} items): ${(defn.reference_values || []).slice(0, 4).join(', ')}`;
  }
  return JSON.stringify(defn);
}

export default function InvalidValuesTabPanel({
  datasetId = null,
  runId = null,
  suggestions = [],
  findings = [],
  invalidOverview = {},
  fallbackColumns = [],
  onDecide,
  onInvalidAction,
  onRescanInvalidValues,
}) {
  const toast = useToast();

  // Dynamic Dataset Columns + Persisted AI / Custom Validation Rules
  const [columns, setColumns] = useState([]);
  const [colsLoading, setColsLoading] = useState(false);
  const [colsError, setColsError] = useState('');

  const [rules, setRules] = useState([]);
  const [aiStatus, setAiStatus] = useState('ready');
  const [suggestingRules, setSuggestingRules] = useState(false);

  // Rule Editor UI states
  const [showRuleEditor, setShowRuleEditor] = useState(true);
  const [targetCol, setTargetCol] = useState('');
  const [customRuleType, setCustomRuleType] = useState('range');
  const [rangeMin, setRangeMin] = useState('');
  const [rangeMax, setRangeMax] = useState('');
  const [gtZero, setGtZero] = useState(false);
  const [allowedDomainCsv, setAllowedDomainCsv] = useState('');
  const [formatRegex, setFormatRegex] = useState('');
  const [referenceCsv, setReferenceCsv] = useState('');
  const [maxDiscountPct, setMaxDiscountPct] = useState('100');
  const [requirePositiveQty, setRequirePositiveQty] = useState(false);
  const [savingRule, setSavingRule] = useState(false);

  // Editing an existing rule inline
  const [editingRuleId, setEditingRuleId] = useState(null);
  const [ruleEditForm, setRuleEditForm] = useState({
    min: '',
    max: '',
    greater_than_zero: false,
    allowedValuesCsv: '',
    regex: '',
    referenceCsv: '',
    explanation: '',
  });
  const [busyRuleId, setBusyRuleId] = useState(null);

  // Suggestions action & expanded AI-assisted edit editor states
  const [busyId, setBusyId] = useState(null);
  const [editingId, setEditingId] = useState(null);
  const [editDraft, setEditDraft] = useState('');
  const [editTargetCol, setEditTargetCol] = useState('');
  const [editSuggestionsLoading, setEditSuggestionsLoading] = useState(false);
  const [editSuggestionsData, setEditSuggestionsData] = useState(null);
  const [editSuggestionsError, setEditSuggestionsError] = useState('');
  const [editActionError, setEditActionError] = useState('');
  const [rescanning, setRescanning] = useState(false);
  const [classificationFilter, setClassificationFilter] = useState('all');

  const fallbackColsRef = useRef([]);
  fallbackColsRef.current = useMemo(() => {
    const overviewCols = (invalidOverview?.available_columns || []).map((c) => ({
      name: c,
      semantic_type: '',
      dtype: '',
    }));
    return overviewCols.length > 0 ? overviewCols : fallbackColumns;
  }, [invalidOverview?.available_columns, fallbackColumns]);

  const loadColumnsAndRules = useCallback(async () => {
    const mergedFallback = fallbackColsRef.current;

    if (!datasetId) {
      setColumns(mergedFallback);
      if (mergedFallback.length > 0) {
        setTargetCol((prev) =>
          mergedFallback.some((c) => c.name === prev) ? prev : mergedFallback[0].name
        );
      }
      return;
    }

    setColsLoading(true);
    setColsError('');
    try {
      const [colRes, ruleRes] = await Promise.all([
        getDatasetColumns(datasetId),
        getValidationRules(datasetId),
      ]);
      const fetchedCols = colRes?.columns || ruleRes?.available_columns || mergedFallback;
      setColumns(fetchedCols);
      setRules(ruleRes?.rules || []);
      if (fetchedCols.length > 0) {
        setTargetCol((prev) =>
          fetchedCols.some((c) => c.name === prev) ? prev : fetchedCols[0].name
        );
      } else {
        setTargetCol('');
      }
    } catch (err) {
      setColsError(extractApiError(err, 'Unable to load dataset columns.'));
      setColumns(mergedFallback);
      if (mergedFallback.length > 0) {
        setTargetCol((prev) =>
          mergedFallback.some((c) => c.name === prev) ? prev : mergedFallback[0].name
        );
      }
    } finally {
      setColsLoading(false);
    }
  }, [datasetId]);

  useEffect(() => {
    loadColumnsAndRules();
  }, [loadColumnsAndRules]);

  const invalidSuggs = useMemo(
    () => suggestions.filter((s) => s.issue_category === 'confirmed_rule_violation'),
    [suggestions]
  );

  const extraInvalidFindings = useMemo(
    () =>
      findings.filter(
        (f) => f.issue_type === 'invalid_date' && f.agent_name === 'data_correction'
      ),
    [findings]
  );

  const categorySummary = useMemo(() => {
    const byCat = {
      range: 0,
      data_type: 0,
      format: 0,
      domain: 0,
      business_rule: 0,
      cross_column: 0,
      reference: 0,
    };
    invalidSuggs.forEach((s) => {
      const ev = s.evidence || {};
      const ref = ev.reference_values || {};
      const c = ev.validation_category || ref.validation_category || 'business_rule';
      byCat[c] = (byCat[c] || 0) + 1;
    });
    const statusCounts = computeCategoryCounts(invalidSuggs);
    const uncertainCount = invalidSuggs.filter(isUncertainInvalidSuggestion).length;
    const confirmedInvalidCount = invalidSuggs.length - uncertainCount;
    const flaggedColSet = new Set(invalidSuggs.map((s) => s.target_column).filter(Boolean));
    const validColsCount = Math.max(0, columns.length - flaggedColSet.size);
    return {
      total: invalidSuggs.length,
      confirmedInvalidCount,
      uncertainCount,
      validColsCount,
      actionable: statusCounts.actionable,
      pending: statusCounts.pending + statusCounts.correction_proposed,
      approved: statusCounts.approved,
      applied: statusCounts.applied,
      numerical: byCat.range + byCat.data_type,
      formats: byCat.format,
      domainAndRef: byCat.domain + byCat.reference,
      business: byCat.business_rule,
      crossColumn: byCat.cross_column,
    };
  }, [invalidSuggs, columns]);

  const filteredInvalidSuggs = useMemo(() => {
    if (classificationFilter === 'invalid') {
      return invalidSuggs.filter((s) => !isUncertainInvalidSuggestion(s));
    }
    if (classificationFilter === 'uncertain') {
      return invalidSuggs.filter((s) => isUncertainInvalidSuggestion(s));
    }
    return invalidSuggs;
  }, [invalidSuggs, classificationFilter]);

  const groupedByColumn = useMemo(() => {
    const map = new Map();
    filteredInvalidSuggs.forEach((s) => {
      const col = s.target_column || 'General';
      if (!map.has(col)) map.set(col, []);
      map.get(col).push(s);
    });
    return Array.from(map.entries()).map(([columnName, items]) => {
      const firstEv = items[0]?.evidence || {};
      const ref = firstEv.reference_values || {};
      const vCat = firstEv.validation_category || ref.validation_category || 'business_rule';
      return {
        columnName,
        items,
        vCat,
        ruleApplied: firstEv.rule_applied || items[0]?.strategy,
        expectedConstraint: firstEv.expected_constraint || ref.expected_constraint || '',
        detectionMethod: firstEv.detection_method || 'Domain Rule Validation',
        explanation: firstEv.explanation || items[0]?.explanation,
      };
    });
  }, [filteredInvalidSuggs]);

  const handleSuggestAiRules = async () => {
    if (!datasetId) return;
    setSuggestingRules(true);
    try {
      const res = await suggestValidationRules(datasetId);
      setRules(res.rules || []);
      if (res.available_columns?.length) setColumns(res.available_columns);
      setAiStatus(res.ai_status || 'not_configured');
      toast.success(res.message || 'Validation rule suggestions updated.');
    } catch (err) {
      toast.error(extractApiError(err, 'Failed to generate rule suggestions.'));
    } finally {
      setSuggestingRules(false);
    }
  };

  const handleSaveCustomRule = async (e) => {
    e.preventDefault();
    const chosenCol = targetCol || columns[0]?.name;
    if (!datasetId || !chosenCol) return;

    let ruleDef = {};
    if (customRuleType === 'range') {
      if (rangeMin === '' && rangeMax === '' && !gtZero) {
        toast.error('Enter at least a minimum or maximum bound.');
        return;
      }
      ruleDef = {
        min: rangeMin !== '' ? Number(rangeMin) : null,
        max: rangeMax !== '' ? Number(rangeMax) : null,
        greater_than_zero: gtZero,
      };
    } else if (customRuleType === 'domain') {
      const list = allowedDomainCsv
        .split(',')
        .map((v) => v.trim())
        .filter(Boolean);
      if (list.length === 0) {
        toast.error('Enter comma-separated approved category values.');
        return;
      }
      ruleDef = { allowed_values: list };
    } else if (customRuleType === 'format') {
      if (!formatRegex.trim()) {
        toast.error('Enter a valid regular expression pattern.');
        return;
      }
      ruleDef = { regex: formatRegex.trim(), format_kind: 'custom_regex' };
    } else if (customRuleType === 'reference') {
      const refList = referenceCsv
        .split(',')
        .map((v) => v.trim())
        .filter(Boolean);
      if (refList.length === 0) {
        toast.error('Enter comma-separated trusted reference values.');
        return;
      }
      ruleDef = { reference_values: refList };
    } else if (customRuleType === 'business_rule') {
      ruleDef = {
        require_positive_quantity: requirePositiveQty,
        max_discount_pct: Number(maxDiscountPct || 100),
      };
    }

    setSavingRule(true);
    try {
      const created = await createCustomValidationRule(datasetId, {
        column_name: chosenCol,
        rule_type: customRuleType,
        rule_definition: ruleDef,
        status: 'approved',
      });
      setRules((prev) => [...prev, created]);
      setRangeMin('');
      setRangeMax('');
      setGtZero(false);
      setAllowedDomainCsv('');
      setFormatRegex('');
      setReferenceCsv('');
      toast.success(`Custom ${customRuleType} rule added for '${chosenCol}'.`);
    } catch (err) {
      toast.error(extractApiError(err, 'Unable to save custom validation rule.'));
    } finally {
      setSavingRule(false);
    }
  };

  const startEditingRule = (rule) => {
    const d = rule.rule_definition || {};
    setEditingRuleId(rule.id);
    setRuleEditForm({
      min: d.min !== null && d.min !== undefined ? String(d.min) : '',
      max: d.max !== null && d.max !== undefined ? String(d.max) : '',
      greater_than_zero: Boolean(d.greater_than_zero),
      allowedValuesCsv: (d.allowed_values || []).join(', '),
      regex: d.regex || '',
      referenceCsv: (d.reference_values || []).join(', '),
      explanation: rule.explanation || '',
    });
  };

  const handleSaveRuleEdit = async (rule) => {
    if (!datasetId) return;
    let nextDef = { ...(rule.rule_definition || {}) };
    if (rule.rule_type === 'range') {
      nextDef = {
        min: ruleEditForm.min !== '' ? Number(ruleEditForm.min) : null,
        max: ruleEditForm.max !== '' ? Number(ruleEditForm.max) : null,
        greater_than_zero: ruleEditForm.greater_than_zero,
      };
    } else if (rule.rule_type === 'domain') {
      nextDef = {
        allowed_values: ruleEditForm.allowedValuesCsv
          .split(',')
          .map((v) => v.trim())
          .filter(Boolean),
      };
    } else if (rule.rule_type === 'format') {
      nextDef = { ...nextDef, regex: ruleEditForm.regex.trim() };
    } else if (rule.rule_type === 'reference') {
      nextDef = {
        reference_values: ruleEditForm.referenceCsv
          .split(',')
          .map((v) => v.trim())
          .filter(Boolean),
      };
    }

    setBusyRuleId(rule.id);
    try {
      const updated = await updateValidationRule(datasetId, rule.id, {
        rule_definition: nextDef,
        explanation: ruleEditForm.explanation,
        status: 'approved',
      });
      setRules((prev) => prev.map((r) => (r.id === updated.id ? updated : r)));
      setEditingRuleId(null);
      toast.success(`Updated and approved rule for '${rule.column_name}'.`);
    } catch (err) {
      toast.error(extractApiError(err, 'Failed to update rule.'));
    } finally {
      setBusyRuleId(null);
    }
  };

  const handleRuleStatusChange = async (ruleId, statusVal) => {
    if (!datasetId) return;
    setBusyRuleId(ruleId);
    try {
      const updated = await updateValidationRule(datasetId, ruleId, { status: statusVal });
      setRules((prev) => prev.map((r) => (r.id === updated.id ? updated : r)));
      toast.success(`Rule marked as ${statusVal}.`);
    } catch (err) {
      toast.error(extractApiError(err, 'Failed to update rule status.'));
    } finally {
      setBusyRuleId(null);
    }
  };

  const handleDeleteRule = async (ruleId) => {
    if (!datasetId) return;
    setBusyRuleId(ruleId);
    try {
      await deleteValidationRule(datasetId, ruleId);
      setRules((prev) => prev.filter((r) => r.id !== ruleId));
      toast.success('Validation rule removed.');
    } catch (err) {
      toast.error(extractApiError(err, 'Failed to delete validation rule.'));
    } finally {
      setBusyRuleId(null);
    }
  };

  const handleApplyRulesRescan = async () => {
    if (!onRescanInvalidValues) return;
    setRescanning(true);
    try {
      await onRescanInvalidValues({});
    } finally {
      setRescanning(false);
    }
  };

  const openEditEditor = async (item) => {
    const hasExistingFix =
      item.action_type === 'replace_value' &&
      item.proposed_value &&
      item.proposed_value !== '[Set to Missing]';
    setEditingId(item.id);
    setEditDraft(hasExistingFix ? item.proposed_value : '');
    setEditTargetCol(item.target_column || '');
    setEditActionError('');
    setEditSuggestionsError('');
    setEditSuggestionsData(null);

    if (!runId) return;
    setEditSuggestionsLoading(true);
    try {
      const data = await getInvalidValueEditSuggestions(runId, item.id);
      setEditSuggestionsData(data);
      const datePair = data?.row_context?._cross_column_date_pair;
      if (datePair?.late_col) {
        setEditTargetCol(item.target_column || datePair.late_col);
      } else if (data?.column_name) {
        setEditTargetCol(data.column_name);
      }
    } catch (err) {
      setEditSuggestionsError(
        extractApiError(err, 'Unable to load AI-assisted replacement suggestions.')
      );
    } finally {
      setEditSuggestionsLoading(false);
    }
  };

  const handleAction = async (id, action, customValue = null, extra = {}) => {
    if (onInvalidAction) {
      setBusyId(id);
      setEditActionError('');
      try {
        await onInvalidAction(id, action, customValue, extra);
        if (action !== 'approve_correction') {
          setEditingId(null);
          setEditSuggestionsData(null);
        }
      } catch (err) {
        setEditActionError(err?.message || 'Validation failed.');
      } finally {
        setBusyId(null);
      }
      return;
    }
    if (!onDecide) return;
    setBusyId(id);
    try {
      await onDecide(id, action === 'reject' ? 'rejected' : 'approved');
    } finally {
      setBusyId(null);
    }
  };

  const approvedRuleCount = rules.filter((r) => r.status === 'approved').length;

  return (
    <div className="space-y-6">
      {/* 6 Summary KPI Cards */}
      <div className="grid grid-cols-2 gap-3 sm:grid-cols-3 lg:grid-cols-6">
        {[
          {
            label: 'Unresolved Invalid Values',
            value: categorySummary.actionable,
            subtitle: `${categorySummary.total} detected, ${categorySummary.applied} applied, ${categorySummary.pending} pending`,
            accent: 'text-rose-700',
          },
          { label: 'Range & Type', value: categorySummary.numerical, accent: 'text-[#101828]' },
          { label: 'Invalid Formats', value: categorySummary.formats, accent: 'text-indigo-700' },
          { label: 'Domain & Reference', value: categorySummary.domainAndRef, accent: 'text-violet-700' },
          { label: 'Business Rules', value: categorySummary.business, accent: 'text-rose-700' },
          { label: 'Cross-Column', value: categorySummary.crossColumn, accent: 'text-sky-700' },
        ].map((card) => (
          <div
            key={card.label}
            className="rounded-2xl border border-sky-200/80 bg-white/95 p-4 shadow-card"
          >
            <p className="text-[11px] font-semibold text-ink-subtle">{card.label}</p>
            <p className={`mt-1 font-mono text-2xl font-bold ${card.accent}`}>{card.value}</p>
            {card.subtitle && (
              <p className="mt-1 text-[10px] text-ink-muted">{card.subtitle}</p>
            )}
          </div>
        ))}
      </div>

      {/* Configure Rules + AI-Assisted Rule Suggestions Panel */}
      <div className="rounded-2xl border border-sky-200/80 bg-white/95 p-6 shadow-card">
        <div className="flex flex-col gap-3 lg:flex-row lg:items-center lg:justify-between">
          <div>
            <div className="flex flex-wrap items-center gap-2">
              <span className="inline-flex items-center gap-1.5 rounded-full bg-[#EAF6FF] px-3 py-1 text-[11px] font-semibold text-sky-700">
                <SlidersHorizontal className="h-3.5 w-3.5" />
                AI-Assisted Validation Rule Configuration
              </span>
              <span className="inline-flex items-center gap-1 rounded-full border border-sky-200 bg-[#F5FAFF] px-2.5 py-0.5 text-[11px] font-semibold text-[#101828]">
                {aiStatus === 'active' ? (
                  <>
                    <Sparkles className="h-3 w-3 text-sky-500" />
                    AI Suggested (Gemini)
                  </>
                ) : (
                  <>
                    <Cpu className="h-3 w-3 text-sky-600" />
                    Deterministic Python Heuristics
                  </>
                )}
              </span>
              <span className="rounded-full bg-emerald-50 px-2.5 py-0.5 text-[11px] font-semibold text-emerald-700 ring-1 ring-emerald-200">
                {approvedRuleCount} Active Approved Rule{approvedRuleCount === 1 ? '' : 's'}
              </span>
            </div>
            <h3 className="mt-2 text-base font-bold text-[#101828]">
              Suggested Rules &amp; Custom Dataset Constraints
            </h3>
            <p className="mt-0.5 text-xs text-ink-muted">
              Review AI/heuristic suggestions below, edit bounds or approved categories, and accept
              before re-scanning. Newly suggested rules never run automatically without approval.
            </p>
          </div>

          <div className="flex flex-wrap items-center gap-2">
            {datasetId && (
              <button
                type="button"
                disabled={suggestingRules}
                onClick={handleSuggestAiRules}
                className="inline-flex items-center gap-1.5 rounded-xl border border-sky-200 bg-[#EAF6FF] px-3.5 py-2 text-xs font-semibold text-sky-900 hover:bg-sky-100 disabled:opacity-60"
              >
                <Sparkles className={`h-3.5 w-3.5 ${suggestingRules ? 'animate-pulse' : ''}`} />
                {suggestingRules ? 'Inspecting Schema...' : 'Suggest AI Rules'}
              </button>
            )}
            <button
              type="button"
              onClick={() => setShowRuleEditor((prev) => !prev)}
              className="rounded-xl border border-sky-200 bg-[#F4FAFF] px-3.5 py-2 text-xs font-semibold text-[#101828] hover:bg-[#EAF6FF]"
            >
              {showRuleEditor ? 'Hide Rule Config' : 'Configure Rules'}
            </button>
            {onRescanInvalidValues && (
              <button
                type="button"
                disabled={rescanning}
                onClick={handleApplyRulesRescan}
                className="inline-flex items-center gap-1.5 rounded-xl bg-[#101828] px-4 py-2 text-xs font-semibold text-white shadow-sm hover:bg-[#1D2939] disabled:opacity-60"
              >
                <RefreshCw className={`h-3.5 w-3.5 text-brand-400 ${rescanning ? 'animate-spin' : ''}`} />
                {rescanning ? 'Validating...' : 'Re-scan With Approved Rules'}
              </button>
            )}
          </div>
        </div>

        {showRuleEditor && (
          <div className="mt-5 space-y-6 border-t border-sky-100 pt-5">
            {/* Section A: AI Suggested & Persisted Column Rules */}
            <div>
              <h4 className="text-xs font-bold uppercase tracking-wider text-[#101828]">
                Column-Wise Rule Suggestions &amp; Approved Rules ({rules.length})
              </h4>

              {rules.length === 0 ? (
                <div className="mt-2 rounded-xl border border-dashed border-sky-200 bg-[#F9FCFF] p-5 text-center text-xs text-ink-muted">
                  No custom or suggested rules stored for this dataset yet. Click{' '}
                  <strong>Suggest AI Rules</strong> above to inspect your uploaded columns, or add a
                  custom rule below.
                </div>
              ) : (
                <div className="mt-3 grid grid-cols-1 gap-3 lg:grid-cols-2">
                  {rules.map((rule) => {
                    const isEditingRule = editingRuleId === rule.id;
                    const isBusy = busyRuleId === rule.id;
                    const isAi = rule.suggestion_source?.includes('Gemini');
                    return (
                      <div
                        key={rule.id}
                        className="flex flex-col justify-between rounded-xl border border-sky-100 bg-[#F9FCFF] p-4"
                      >
                        <div>
                          <div className="flex flex-wrap items-start justify-between gap-2">
                            <div className="flex flex-wrap items-center gap-1.5">
                              <span className="font-mono text-xs font-bold text-[#101828]">
                                {rule.column_name}
                              </span>
                              <span className="rounded-full bg-[#EAF6FF] px-2 py-0.5 text-[10px] font-semibold uppercase text-sky-800">
                                {rule.rule_type.replace('_', ' ')}
                              </span>
                              <span className="rounded-full border border-sky-200 bg-white px-2 py-0.5 text-[10px] font-semibold text-[#101828]">
                                {rule.suggestion_source}
                              </span>
                              {rule.is_edited && (
                                <span className="rounded-full bg-indigo-50 px-2 py-0.5 text-[10px] font-semibold text-indigo-700">
                                  Edited
                                </span>
                              )}
                            </div>
                            <span
                              className={`inline-flex rounded-full px-2.5 py-0.5 text-[10px] font-bold capitalize ring-1 ring-inset ${
                                STATUS_BADGE[rule.status] || STATUS_BADGE.pending
                              }`}
                            >
                              {rule.status}
                            </span>
                          </div>

                          <p className="mt-1.5 text-xs font-bold text-[#101828]">
                            {rule.rule_name}
                          </p>
                          <p className="mt-0.5 font-mono text-[11px] font-semibold text-sky-800">
                            {formatRuleConstraint(rule)}
                          </p>
                          <p className="mt-1.5 text-xs leading-relaxed text-ink-muted">
                            {rule.explanation}
                          </p>

                          <div className="mt-2 flex flex-wrap items-center gap-2 text-[10px] text-ink-subtle">
                            <span>Confidence: {Math.round((rule.confidence || 0) * 100)}%</span>
                            {rule.evidence?.min !== undefined && (
                              <span>
                                &bull; Observed range: [{rule.evidence.min}, {rule.evidence.max}]
                              </span>
                            )}
                            {rule.evidence?.sample_values?.length > 0 && (
                              <span>
                                &bull; Samples: {rule.evidence.sample_values.slice(0, 3).join(', ')}
                              </span>
                            )}
                            {isAi && <span>&bull; Verified by schema profile</span>}
                          </div>

                          {isEditingRule && (
                            <div className="mt-3 space-y-2 rounded-lg border border-sky-200 bg-white p-3 text-xs">
                              {rule.rule_type === 'range' && (
                                <div className="grid grid-cols-2 gap-2">
                                  <input
                                    type="number"
                                    placeholder="Min bound"
                                    value={ruleEditForm.min}
                                    onChange={(e) =>
                                      setRuleEditForm((p) => ({ ...p, min: e.target.value }))
                                    }
                                    className="rounded border border-sky-200 px-2 py-1 font-mono text-xs"
                                  />
                                  <input
                                    type="number"
                                    placeholder="Max bound"
                                    value={ruleEditForm.max}
                                    onChange={(e) =>
                                      setRuleEditForm((p) => ({ ...p, max: e.target.value }))
                                    }
                                    className="rounded border border-sky-200 px-2 py-1 font-mono text-xs"
                                  />
                                </div>
                              )}
                              {rule.rule_type === 'domain' && (
                                <input
                                  type="text"
                                  placeholder="Approved values (comma-separated)"
                                  value={ruleEditForm.allowedValuesCsv}
                                  onChange={(e) =>
                                    setRuleEditForm((p) => ({
                                      ...p,
                                      allowedValuesCsv: e.target.value,
                                    }))
                                  }
                                  className="w-full rounded border border-sky-200 px-2 py-1 text-xs"
                                />
                              )}
                              {rule.rule_type === 'format' && (
                                <input
                                  type="text"
                                  placeholder="Regex pattern"
                                  value={ruleEditForm.regex}
                                  onChange={(e) =>
                                    setRuleEditForm((p) => ({ ...p, regex: e.target.value }))
                                  }
                                  className="w-full rounded border border-sky-200 px-2 py-1 font-mono text-xs"
                                />
                              )}
                              {rule.rule_type === 'reference' && (
                                <input
                                  type="text"
                                  placeholder="Trusted reference values (comma-separated)"
                                  value={ruleEditForm.referenceCsv}
                                  onChange={(e) =>
                                    setRuleEditForm((p) => ({
                                      ...p,
                                      referenceCsv: e.target.value,
                                    }))
                                  }
                                  className="w-full rounded border border-sky-200 px-2 py-1 font-mono text-xs"
                                />
                              )}
                              <input
                                type="text"
                                placeholder="Reason / explanation"
                                value={ruleEditForm.explanation}
                                onChange={(e) =>
                                  setRuleEditForm((p) => ({ ...p, explanation: e.target.value }))
                                }
                                className="w-full rounded border border-sky-200 px-2 py-1 text-xs"
                              />
                              <div className="flex justify-end gap-1.5">
                                <button
                                  type="button"
                                  disabled={isBusy}
                                  onClick={() => handleSaveRuleEdit(rule)}
                                  className="rounded bg-emerald-600 px-2.5 py-1 text-[11px] font-semibold text-white"
                                >
                                  Save &amp; Approve
                                </button>
                                <button
                                  type="button"
                                  onClick={() => setEditingRuleId(null)}
                                  className="rounded border border-slate-200 px-2 py-1 text-[11px] text-ink-muted"
                                >
                                  Cancel
                                </button>
                              </div>
                            </div>
                          )}
                        </div>

                        <div className="mt-3 flex flex-wrap items-center justify-end gap-1.5 border-t border-sky-100 pt-2.5">
                          <button
                            type="button"
                            disabled={isBusy || rule.status === 'approved'}
                            onClick={() => handleRuleStatusChange(rule.id, 'approved')}
                            className="inline-flex items-center gap-1 rounded-lg border border-emerald-200 bg-white px-2.5 py-1 text-[11px] font-semibold text-emerald-700 hover:bg-emerald-50 disabled:opacity-50"
                          >
                            <Check className="h-3 w-3" />
                            Accept
                          </button>
                          <button
                            type="button"
                            disabled={isBusy}
                            onClick={() => startEditingRule(rule)}
                            className="inline-flex items-center gap-1 rounded-lg border border-sky-200 bg-white px-2.5 py-1 text-[11px] font-semibold text-sky-800 hover:bg-[#EAF6FF]"
                          >
                            <Edit3 className="h-3 w-3" />
                            Edit
                          </button>
                          <button
                            type="button"
                            disabled={isBusy || rule.status === 'rejected'}
                            onClick={() => handleRuleStatusChange(rule.id, 'rejected')}
                            className="inline-flex items-center gap-1 rounded-lg border border-rose-200 bg-white px-2.5 py-1 text-[11px] font-semibold text-rose-600 hover:bg-rose-50 disabled:opacity-50"
                          >
                            <X className="h-3 w-3" />
                            Reject
                          </button>
                          <button
                            type="button"
                            disabled={isBusy || rule.status === 'disabled'}
                            onClick={() => handleRuleStatusChange(rule.id, 'disabled')}
                            className="inline-flex items-center gap-1 rounded-lg border border-slate-200 bg-white px-2.5 py-1 text-[11px] font-semibold text-ink-muted hover:bg-slate-50 disabled:opacity-50"
                          >
                            <Ban className="h-3 w-3" />
                            Disable
                          </button>
                          <button
                            type="button"
                            disabled={isBusy}
                            onClick={() => handleDeleteRule(rule.id)}
                            title="Delete rule"
                            className="rounded-lg p-1 text-slate-400 hover:bg-rose-50 hover:text-rose-600"
                          >
                            <Trash2 className="h-3.5 w-3.5" />
                          </button>
                        </div>
                      </div>
                    );
                  })}
                </div>
              )}
            </div>

            {/* Section B: Add Custom Validation Rule with Live Target Column Dropdown */}
            <form
              onSubmit={handleSaveCustomRule}
              className="rounded-xl border border-sky-100 bg-[#F9FCFF] p-4"
            >
              <div className="flex flex-wrap items-center justify-between gap-2">
                <h4 className="text-xs font-bold uppercase tracking-wider text-[#101828]">
                  Add Custom Validation Rule
                </h4>
                {colsLoading && (
                  <span className="text-[11px] text-sky-700">Loading dataset columns...</span>
                )}
                {colsError && (
                  <span className="inline-flex items-center gap-1 text-[11px] text-rose-600">
                    <AlertCircle className="h-3 w-3" />
                    {colsError}
                  </span>
                )}
              </div>

              <div className="mt-3 grid grid-cols-1 gap-3 sm:grid-cols-2 lg:grid-cols-6">
                <label className="block text-xs lg:col-span-2">
                  <span className="font-semibold text-ink-muted">Target Column</span>
                  <select
                    aria-label="Target Column"
                    value={targetCol}
                    disabled={colsLoading || columns.length === 0}
                    onChange={(e) => setTargetCol(e.target.value)}
                    className="mt-1 w-full rounded-lg border border-sky-200 bg-white px-2.5 py-2 font-mono text-xs font-semibold text-[#101828] disabled:opacity-60"
                  >
                    {columns.length === 0 ? (
                      <option value="">No columns available</option>
                    ) : (
                      columns.map((c) => (
                        <option key={c.name} value={c.name}>
                          {c.name}
                          {c.semantic_type
                            ? ` (${c.semantic_type})`
                            : c.dtype
                              ? ` (${c.dtype})`
                              : ''}
                        </option>
                      ))
                    )}
                  </select>
                </label>

                <label className="block text-xs">
                  <span className="font-semibold text-ink-muted">Rule Type</span>
                  <select
                    aria-label="Rule Type"
                    value={customRuleType}
                    onChange={(e) => setCustomRuleType(e.target.value)}
                    className="mt-1 w-full rounded-lg border border-sky-200 bg-white px-2.5 py-2 text-xs font-semibold text-[#101828]"
                  >
                    <option value="range">Range (Min / Max)</option>
                    <option value="domain">Approved Categories</option>
                    <option value="format">Format Regex</option>
                    <option value="reference">Reference List</option>
                    <option value="business_rule">Business Constraint</option>
                  </select>
                </label>

                {customRuleType === 'range' && (
                  <>
                    <label className="block text-xs">
                      <span className="font-semibold text-ink-muted">Min Bound</span>
                      <input
                        type="number"
                        placeholder="e.g. 0"
                        value={rangeMin}
                        onChange={(e) => setRangeMin(e.target.value)}
                        className="mt-1 w-full rounded-lg border border-sky-200 bg-white px-2.5 py-2 font-mono text-xs"
                      />
                    </label>
                    <label className="block text-xs">
                      <span className="font-semibold text-ink-muted">Max Bound</span>
                      <input
                        type="number"
                        placeholder="e.g. 120"
                        value={rangeMax}
                        onChange={(e) => setRangeMax(e.target.value)}
                        className="mt-1 w-full rounded-lg border border-sky-200 bg-white px-2.5 py-2 font-mono text-xs"
                      />
                    </label>
                  </>
                )}

                {customRuleType === 'domain' && (
                  <label className="block text-xs lg:col-span-2">
                    <span className="font-semibold text-ink-muted">
                      Approved Categories (comma-separated)
                    </span>
                    <input
                      type="text"
                      placeholder="e.g. Active, Inactive, On Leave"
                      value={allowedDomainCsv}
                      onChange={(e) => setAllowedDomainCsv(e.target.value)}
                      className="mt-1 w-full rounded-lg border border-sky-200 bg-white px-2.5 py-2 text-xs"
                    />
                  </label>
                )}

                {customRuleType === 'format' && (
                  <label className="block text-xs lg:col-span-2">
                    <span className="font-semibold text-ink-muted">Format Regex</span>
                    <input
                      type="text"
                      placeholder="e.g. ^\d{5}$"
                      value={formatRegex}
                      onChange={(e) => setFormatRegex(e.target.value)}
                      className="mt-1 w-full rounded-lg border border-sky-200 bg-white px-2.5 py-2 font-mono text-xs"
                    />
                  </label>
                )}

                {customRuleType === 'reference' && (
                  <label className="block text-xs lg:col-span-2">
                    <span className="font-semibold text-ink-muted">
                      Trusted Reference List (comma-separated)
                    </span>
                    <input
                      type="text"
                      placeholder="e.g. C001, C002, C003"
                      value={referenceCsv}
                      onChange={(e) => setReferenceCsv(e.target.value)}
                      className="mt-1 w-full rounded-lg border border-sky-200 bg-white px-2.5 py-2 font-mono text-xs"
                    />
                  </label>
                )}

                {customRuleType === 'business_rule' && (
                  <>
                    <label className="block text-xs">
                      <span className="font-semibold text-ink-muted">Max Discount %</span>
                      <input
                        type="number"
                        value={maxDiscountPct}
                        onChange={(e) => setMaxDiscountPct(e.target.value)}
                        className="mt-1 w-full rounded-lg border border-sky-200 bg-white px-2.5 py-2 font-mono text-xs"
                      />
                    </label>
                    <label className="flex items-center gap-2 pt-6 text-xs font-semibold text-[#101828]">
                      <input
                        type="checkbox"
                        checked={requirePositiveQty}
                        onChange={(e) => setRequirePositiveQty(e.target.checked)}
                        className="h-4 w-4 accent-sky-600"
                      />
                      Quantity &gt; 0
                    </label>
                  </>
                )}

                <div className="flex items-end">
                  <button
                    type="submit"
                    disabled={savingRule || columns.length === 0}
                    className="inline-flex w-full items-center justify-center gap-1 rounded-lg bg-[#101828] px-3 py-2 text-xs font-semibold text-white hover:bg-[#1D2939] disabled:opacity-50"
                  >
                    <Plus className="h-3.5 w-3.5 text-brand-400" />
                    {savingRule ? 'Saving...' : 'Add Custom Rule'}
                  </button>
                </div>
              </div>
            </form>
          </div>
        )}
      </div>

      {extraInvalidFindings.length > 0 && (
        <div className="rounded-2xl border border-amber-200 bg-amber-50/70 p-4 shadow-card">
          <p className="text-xs font-bold uppercase tracking-wider text-amber-900">
            Unparseable Date Findings ({extraInvalidFindings.length})
          </p>
          <div className="mt-2 space-y-1 text-xs text-amber-900">
            {extraInvalidFindings.map((f) => (
              <p key={f.id}>
                <span className="font-mono font-bold">{f.column_name}</span> (Row {f.row_number}):{' '}
                {f.description}
              </p>
            ))}
          </div>
        </div>
      )}

      {invalidSuggs.length === 0 ? (
        <div className="rounded-2xl border border-sky-200/80 bg-white/95 p-12 text-center shadow-card">
          <CheckCircle2 className="mx-auto h-9 w-9 text-emerald-600" />
          <h3 className="mt-3 text-base font-bold text-[#101828]">All Columns Valid Under Active Constraints</h3>
          <p className="mt-1 text-xs text-ink-muted">
            No records violated your active approved range, data type, format, domain, business,
            cross-column, or reference rules.
          </p>
        </div>
      ) : (
        <div className="space-y-4">
          {/* Generalized Classification Filter & Valid Summary */}
          <div className="flex flex-wrap items-center justify-between gap-3 rounded-2xl border border-sky-200/80 bg-white/95 px-5 py-3.5 shadow-card">
            <div className="flex flex-wrap items-center gap-2 text-xs">
              {[
                { key: 'all', label: `All Flagged (${categorySummary.total})` },
                { key: 'invalid', label: `Invalid (${categorySummary.confirmedInvalidCount})` },
                { key: 'uncertain', label: `Needs Review (${categorySummary.uncertainCount})` },
              ].map((pill) => (
                <button
                  key={pill.key}
                  type="button"
                  onClick={() => setClassificationFilter(pill.key)}
                  className={`rounded-lg px-3 py-1 font-semibold transition-all ${
                    classificationFilter === pill.key
                      ? 'bg-[#101828] text-white'
                      : 'border border-sky-200 bg-[#F8FBFF] text-[#101828] hover:bg-[#EAF6FF]'
                  }`}
                >
                  {pill.label}
                </button>
              ))}
            </div>
            <span className="inline-flex items-center gap-1.5 rounded-full bg-emerald-50 px-3 py-1 text-[11px] font-semibold text-emerald-700 ring-1 ring-inset ring-emerald-200">
              <CheckCircle2 className="h-3.5 w-3.5" />
              Valid Columns: {categorySummary.validColsCount} / {columns.length || categorySummary.validColsCount}
            </span>
          </div>

          {groupedByColumn.map((group) => {
            const catMeta = CATEGORY_BADGE[group.vCat] || CATEGORY_BADGE.business_rule;
            return (
              <div
                key={group.columnName}
                className="rounded-2xl border border-sky-200/80 bg-white/95 p-6 shadow-card"
              >
                <div className="flex flex-wrap items-start justify-between gap-3">
                  <div>
                    <div className="flex flex-wrap items-center gap-2">
                      <span className="font-mono text-sm font-bold text-[#101828]">
                        {group.columnName}
                      </span>
                      <span
                        className={`inline-flex items-center gap-1 rounded-full px-2.5 py-0.5 text-[11px] font-semibold ring-1 ring-inset ${catMeta.cls}`}
                      >
                        <ShieldAlert className="h-3 w-3" />
                        {catMeta.label} ({group.items.length})
                      </span>
                      <span className="inline-flex items-center rounded-full border border-sky-200 bg-[#F4FAFF] px-2.5 py-0.5 text-[11px] font-semibold text-[#101828]">
                        {group.detectionMethod}
                      </span>
                    </div>
                    <p className="mt-1.5 text-xs font-semibold text-[#101828]">
                      Rule: <span className="text-rose-700">{group.ruleApplied}</span>
                      {group.expectedConstraint && (
                        <span className="ml-2 font-normal text-ink-muted">
                          (Expected: <span className="font-mono">{group.expectedConstraint}</span>)
                        </span>
                      )}
                    </p>
                  </div>
                </div>

                <div className="custom-scrollbar mt-4 overflow-x-auto rounded-xl border border-sky-100">
                  <table className="min-w-full divide-y divide-sky-100 text-left text-xs">
                    <thead className="bg-[#F5FAFF] text-ink-subtle">
                      <tr>
                        <th className="px-4 py-2.5 font-semibold">Row #</th>
                        <th className="px-4 py-2.5 font-semibold">Original &rarr; Proposed</th>
                        <th className="px-4 py-2.5 font-semibold">Constraint &amp; Reasoning</th>
                        <th className="px-4 py-2.5 font-semibold">Status</th>
                        <th className="px-4 py-2.5 text-right font-semibold">
                          Approve / Edit / Actions
                        </th>
                      </tr>
                    </thead>
                    <tbody className="divide-y divide-sky-50 bg-white">
                      {group.items.map((item) => {
                        const ev = item.evidence || {};
                        const ref = ev.reference_values || {};
                        const isApplied = item.status === 'applied';
                        const isBusy = busyId === item.id;
                        const isEditing = editingId === item.id;
                        const isUncertain = isUncertainInvalidSuggestion(item);
                        const isStatEstimate =
                          ref.correction_basis === 'statistical_estimation' &&
                          item.action_type === 'manual_review';
                        const hasVerifiedDirectFix =
                          !isUncertain &&
                          !isStatEstimate &&
                          (item.action_type === 'replace_value' ||
                            item.action_type === 'set_missing' ||
                            item.action_type === 'remove_record');
                        const hasDirectFix =
                          item.action_type === 'replace_value' ||
                          item.action_type === 'set_missing' ||
                          item.action_type === 'remove_record';
                        const clsMeta = isUncertain
                          ? CLASSIFICATION_BADGE.uncertain
                          : CLASSIFICATION_BADGE.invalid;
                        const optionalEst =
                          ref.optional_estimate ||
                          ref.optional_statistical_estimate ||
                          (isUncertain ? ref.candidate_canonical : null);
                        const selectedTier = ref.selected_trust_tier;
                        const tierMeta = selectedTier ? TRUST_BADGE[selectedTier] : null;
                        const datePair = editSuggestionsData?.row_context?._cross_column_date_pair;

                        return (
                          <React.Fragment key={item.id}>
                            <tr className="hover:bg-[#F8FBFF]">
                              <td className="whitespace-nowrap px-4 py-3 font-mono font-bold text-[#101828]">
                                <div>Row {item.row_number}</div>
                                <span
                                  className={`mt-1 inline-flex rounded-full px-2 py-0.5 text-[10px] font-bold ring-1 ring-inset ${clsMeta.cls}`}
                                >
                                  {clsMeta.label}
                                </span>
                              </td>
                              <td className="px-4 py-3">
                                <div className="flex flex-wrap items-center gap-2">
                                  <span className="rounded-lg bg-rose-50 px-2.5 py-1 font-mono text-[11px] font-semibold text-rose-700 ring-1 ring-rose-200">
                                    {item.original_value}
                                  </span>
                                  <ArrowRight className="h-3.5 w-3.5 text-sky-500" />
                                  {hasVerifiedDirectFix ? (
                                    <span className="rounded-lg bg-emerald-50 px-2.5 py-1 font-mono text-[11px] font-semibold text-emerald-700 ring-1 ring-emerald-200">
                                      {item.proposed_value}
                                    </span>
                                  ) : isUncertain ? (
                                    <span className="inline-flex items-center gap-1 rounded-lg bg-amber-50 px-2.5 py-1 font-mono text-[11px] font-semibold text-amber-800 ring-1 ring-amber-200">
                                      <AlertTriangle className="h-3 w-3" />
                                      Needs Human Review
                                    </span>
                                  ) : (
                                    <span className="inline-flex items-center gap-1 rounded-lg bg-amber-50 px-2.5 py-1 font-mono text-[11px] font-semibold text-amber-800 ring-1 ring-amber-200">
                                      <AlertTriangle className="h-3 w-3" />
                                      {isStatEstimate
                                        ? `Estimate: ${item.proposed_value} (Approval Req.)`
                                        : item.proposed_value}
                                    </span>
                                  )}
                                  {tierMeta && (
                                    <span
                                      className={`inline-flex rounded-full px-2 py-0.5 text-[10px] font-semibold ring-1 ring-inset ${tierMeta.cls}`}
                                    >
                                      {tierMeta.label}
                                    </span>
                                  )}
                                </div>
                                {isUncertain && optionalEst && (
                                  <p className="mt-1 font-mono text-[10px] text-ink-subtle">
                                    Optional estimate (unverified): {String(optionalEst)}
                                  </p>
                                )}
                              </td>
                              <td className="max-w-md px-4 py-3">
                                <p className="text-xs font-medium text-[#101828]">
                                  {ev.explanation || item.explanation}
                                </p>
                                {(ev.expected_constraint || ref.expected_constraint) && (
                                  <p className="mt-1 font-mono text-[11px] text-sky-800">
                                    Expected: {ev.expected_constraint || ref.expected_constraint}
                                    {ev.confidence !== null && ev.confidence !== undefined
                                      ? ` • ${Math.round(ev.confidence * 100)}% conf.`
                                      : ''}
                                  </p>
                                )}
                              </td>
                              <td className="whitespace-nowrap px-4 py-3">
                                <span
                                  className={`inline-flex rounded-full px-2.5 py-0.5 text-[11px] font-semibold capitalize ring-1 ring-inset ${
                                    STATUS_BADGE[item.status] || STATUS_BADGE.pending
                                  }`}
                                >
                                  {item.status.replace('_', ' ')}
                                </span>
                              </td>
                              <td className="whitespace-nowrap px-4 py-3 text-right">
                                {isApplied ? (
                                  <span className="text-[11px] font-semibold text-sky-700">
                                    Applied
                                  </span>
                                ) : (
                                  <div className="inline-flex flex-wrap items-center justify-end gap-1">
                                    {item.status === 'correction_proposed' && (
                                      <button
                                        type="button"
                                        disabled={isBusy}
                                        onClick={() => handleAction(item.id, 'approve_correction')}
                                        className="inline-flex items-center gap-1 rounded-lg bg-emerald-600 px-2.5 py-1 text-[11px] font-semibold text-white hover:bg-emerald-700 disabled:opacity-60"
                                      >
                                        <Check className="h-3 w-3" />
                                        Approve
                                      </button>
                                    )}
                                    {item.status !== 'correction_proposed' && hasDirectFix && (
                                      <button
                                        type="button"
                                        disabled={isBusy || item.status === 'approved'}
                                        onClick={() => onDecide(item.id, 'approved')}
                                        className={`inline-flex items-center gap-1 rounded-lg px-2 py-1 text-[11px] font-semibold ${
                                          item.status === 'approved'
                                            ? 'bg-emerald-600 text-white'
                                            : 'border border-emerald-200 bg-white text-emerald-700 hover:bg-emerald-50'
                                        } disabled:opacity-60`}
                                      >
                                        <Check className="h-3 w-3" />
                                        Approve
                                      </button>
                                    )}
                                    <button
                                      type="button"
                                      disabled={isBusy}
                                      onClick={() =>
                                        isEditing ? setEditingId(null) : openEditEditor(item)
                                      }
                                      className={`inline-flex items-center gap-1 rounded-lg border px-2 py-1 text-[11px] font-semibold ${
                                        isEditing
                                          ? 'border-sky-500 bg-[#101828] text-white'
                                          : 'border-sky-200 bg-[#F4FAFF] text-sky-800 hover:bg-[#EAF6FF]'
                                      }`}
                                    >
                                      <Edit3 className="h-3 w-3" />
                                      {isEditing ? 'Close Edit' : 'Edit'}
                                    </button>
                                    <button
                                      type="button"
                                      disabled={isBusy}
                                      title="Set invalid cell to missing (null)"
                                      onClick={() => handleAction(item.id, 'set_missing')}
                                      className="inline-flex items-center gap-1 rounded-lg border border-slate-200 bg-white px-2 py-1 text-[11px] font-semibold text-[#101828] hover:bg-slate-50"
                                    >
                                      <Eraser className="h-3 w-3" />
                                      Set Null
                                    </button>
                                    <button
                                      type="button"
                                      disabled={isBusy}
                                      title="Remove invalid record on cleaned export"
                                      onClick={() => handleAction(item.id, 'remove_record')}
                                      className="inline-flex items-center gap-1 rounded-lg border border-rose-200 bg-white px-2 py-1 text-[11px] font-semibold text-rose-700 hover:bg-rose-50"
                                    >
                                      <Trash2 className="h-3 w-3" />
                                      Remove
                                    </button>
                                    <button
                                      type="button"
                                      disabled={isBusy || item.status === 'rejected'}
                                      onClick={() => handleAction(item.id, 'reject')}
                                      className={`inline-flex items-center gap-1 rounded-lg px-2 py-1 text-[11px] font-semibold ${
                                        item.status === 'rejected'
                                          ? 'bg-rose-600 text-white'
                                          : 'border border-rose-200 bg-white text-rose-600 hover:bg-rose-50'
                                      } disabled:opacity-60`}
                                    >
                                      <X className="h-3 w-3" />
                                      Reject
                                    </button>
                                    <button
                                      type="button"
                                      disabled={isBusy}
                                      onClick={() => handleAction(item.id, 'manual_review')}
                                      className="inline-flex items-center gap-1 rounded-lg border border-amber-200 bg-amber-50 px-2 py-1 text-[11px] font-semibold text-amber-800 hover:bg-amber-100"
                                    >
                                      <Eye className="h-3 w-3" />
                                      Review
                                    </button>
                                  </div>
                                )}
                              </td>
                            </tr>

                            {/* Expanded AI-Assisted Evidence-Backed Correction Editor */}
                            {isEditing && !isApplied && (
                              <tr className="bg-[#F6FBFF]">
                                <td colSpan={5} className="px-5 py-4">
                                  <div className="space-y-4 rounded-2xl border border-sky-200 bg-white p-5 shadow-sm">
                                    <div className="flex flex-wrap items-start justify-between gap-3 border-b border-sky-100 pb-3">
                                      <div>
                                        <div className="flex flex-wrap items-center gap-2">
                                          <span className="inline-flex items-center gap-1.5 rounded-full bg-[#EAF6FF] px-2.5 py-0.5 text-[11px] font-semibold text-sky-800">
                                            <Sparkles className="h-3 w-3" />
                                            AI-Assisted Correction Editor
                                          </span>
                                          <span className="font-mono text-xs font-bold text-[#101828]">
                                            {item.target_column} &bull; Row {item.row_number}
                                          </span>
                                        </div>
                                        <p className="mt-1.5 text-xs text-ink-muted">
                                          Original:{' '}
                                          <span className="rounded bg-rose-50 px-1.5 py-0.5 font-mono font-semibold text-rose-700">
                                            {item.original_value}
                                          </span>{' '}
                                          &bull; Rule:{' '}
                                          <strong className="text-[#101828]">
                                            {editSuggestionsData?.validation_rule ||
                                              ev.rule_applied ||
                                              item.strategy}
                                          </strong>
                                        </p>
                                      </div>
                                      <button
                                        type="button"
                                        onClick={() => setEditingId(null)}
                                        className="rounded-lg p-1 text-ink-subtle hover:bg-slate-100"
                                        aria-label="Close editor"
                                      >
                                        <X className="h-4 w-4" />
                                      </button>
                                    </div>

                                    {editSuggestionsLoading ? (
                                      <div className="flex items-center gap-2 rounded-xl border border-sky-100 bg-[#F9FCFF] p-4 text-xs font-medium text-sky-800">
                                        <RefreshCw className="h-4 w-4 animate-spin" />
                                        Inspecting row context, linked records, and reference
                                        rules...
                                      </div>
                                    ) : editSuggestionsError ? (
                                      <div className="rounded-xl border border-rose-200 bg-rose-50 p-3 text-xs text-rose-800">
                                        {editSuggestionsError}
                                      </div>
                                    ) : (
                                      <>
                                        {/* Suggested Values List */}
                                        {editSuggestionsData?.suggestions?.length > 0 ? (
                                          <div className="space-y-2.5">
                                            <p className="text-[11px] font-bold uppercase tracking-wider text-[#101828]">
                                              Evidence-Backed Suggestions (
                                              {editSuggestionsData.suggestions.length})
                                            </p>
                                            <div className="grid grid-cols-1 gap-3 lg:grid-cols-2">
                                              {editSuggestionsData.suggestions.map((opt) => {
                                                const tMeta =
                                                  TRUST_BADGE[opt.trust_tier] ||
                                                  TRUST_BADGE.inferred;
                                                return (
                                                  <div
                                                    key={opt.option_id}
                                                    className="flex flex-col justify-between rounded-xl border border-sky-200 bg-[#F9FCFF] p-3.5"
                                                  >
                                                    <div>
                                                      <div className="flex flex-wrap items-center justify-between gap-2">
                                                        <div className="flex flex-wrap items-center gap-1.5">
                                                          <span className="rounded-lg bg-emerald-50 px-2.5 py-1 font-mono text-xs font-bold text-emerald-800 ring-1 ring-emerald-200">
                                                            {opt.proposed_value}
                                                          </span>
                                                          {opt.target_column && (
                                                            <span className="rounded bg-slate-100 px-1.5 py-0.5 font-mono text-[10px] font-semibold text-[#101828]">
                                                              col: {opt.target_column}
                                                            </span>
                                                          )}
                                                          <span
                                                            className={`inline-flex rounded-full px-2 py-0.5 text-[10px] font-bold ring-1 ring-inset ${tMeta.cls}`}
                                                          >
                                                            {tMeta.label}
                                                          </span>
                                                        </div>
                                                        <span className="rounded-full border border-sky-200 bg-white px-2 py-0.5 text-[10px] font-semibold text-[#101828]">
                                                          {opt.source_type} &bull;{' '}
                                                          {Math.round(opt.confidence * 100)}%
                                                        </span>
                                                      </div>

                                                      <p className="mt-2 text-xs font-medium text-[#101828]">
                                                        {opt.reason}
                                                      </p>
                                                      <p className="mt-1 text-[11px] text-ink-muted">
                                                        <strong>Evidence:</strong> {opt.evidence}
                                                      </p>
                                                      {opt.calculation && (
                                                        <p className="mt-1.5 rounded bg-[#EAF6FF] px-2 py-1 font-mono text-[11px] font-semibold text-sky-900">
                                                          Calculation: {opt.calculation}
                                                        </p>
                                                      )}
                                                    </div>

                                                    <div className="mt-3 flex flex-wrap items-center justify-end gap-1.5 border-t border-sky-100 pt-2.5">
                                                      <button
                                                        type="button"
                                                        disabled={isBusy}
                                                        onClick={() => {
                                                          setEditDraft(opt.proposed_value);
                                                          if (opt.target_column) {
                                                            setEditTargetCol(opt.target_column);
                                                          }
                                                        }}
                                                        className="rounded-lg border border-sky-200 bg-white px-2.5 py-1 text-[11px] font-semibold text-sky-800 hover:bg-[#EAF6FF]"
                                                      >
                                                        Edit Before Saving
                                                      </button>
                                                      <button
                                                        type="button"
                                                        disabled={isBusy}
                                                        onClick={() =>
                                                          handleAction(
                                                            item.id,
                                                            'propose_correction',
                                                            opt.proposed_value,
                                                            {
                                                              target_column_override:
                                                                opt.target_column || null,
                                                              suggestion_source: opt.source_type,
                                                              trust_tier: opt.trust_tier,
                                                              selected_reason: opt.reason,
                                                            }
                                                          )
                                                        }
                                                        className="inline-flex items-center gap-1 rounded-lg bg-[#101828] px-3 py-1 text-[11px] font-semibold text-white hover:bg-[#1D2939] disabled:opacity-60"
                                                      >
                                                        <Check className="h-3 w-3 text-brand-400" />
                                                        Accept Suggestion
                                                      </button>
                                                    </div>
                                                  </div>
                                                );
                                              })}
                                            </div>
                                          </div>
                                        ) : null}

                                        {editSuggestionsData?.fallback_message && (
                                          <div
                                            className={`flex items-start gap-2 rounded-xl border px-3.5 py-2.5 text-xs ${
                                              editSuggestionsData.has_verified_suggestion
                                                ? 'border-sky-200 bg-[#F4FAFF] text-sky-900'
                                                : 'border-amber-200 bg-amber-50/80 text-amber-900'
                                            }`}
                                          >
                                            <AlertTriangle className="mt-0.5 h-4 w-4 shrink-0" />
                                            <span>{editSuggestionsData.fallback_message}</span>
                                          </div>
                                        )}
                                      </>
                                    )}

                                    {/* Cross-column date selector + Category chips + Manual Input */}
                                    <div className="space-y-3 rounded-xl border border-sky-100 bg-[#F9FCFF] p-3.5">
                                      {datePair && (
                                        <div className="flex flex-wrap items-center gap-2 text-xs">
                                          <span className="font-semibold text-[#101828]">
                                            Target Date Column:
                                          </span>
                                          {[
                                            {
                                              col: datePair.early_col,
                                              val: datePair.early_value,
                                            },
                                            {
                                              col: datePair.late_col,
                                              val: datePair.late_value,
                                            },
                                          ].map((dp) => (
                                            <button
                                              key={dp.col}
                                              type="button"
                                              onClick={() => setEditTargetCol(dp.col)}
                                              className={`rounded-lg px-2.5 py-1 font-mono text-[11px] font-semibold ${
                                                editTargetCol === dp.col
                                                  ? 'bg-[#101828] text-white'
                                                  : 'border border-sky-200 bg-white text-[#101828]'
                                              }`}
                                            >
                                              {dp.col}: {dp.val ?? 'null'}
                                            </button>
                                          ))}
                                        </div>
                                      )}

                                      {editSuggestionsData?.allowed_categories?.length > 0 && (
                                        <div className="flex flex-wrap items-center gap-1.5 text-[11px]">
                                          <span className="font-semibold text-ink-muted">
                                            Approved Categories:
                                          </span>
                                          {editSuggestionsData.allowed_categories.map((cat) => (
                                            <button
                                              key={cat}
                                              type="button"
                                              onClick={() => setEditDraft(cat)}
                                              className="rounded-lg border border-sky-200 bg-white px-2.5 py-0.5 font-semibold text-[#101828] hover:bg-[#EAF6FF]"
                                            >
                                              {cat}
                                            </button>
                                          ))}
                                        </div>
                                      )}

                                      <div className="flex flex-wrap items-center gap-2">
                                        <input
                                          type="text"
                                          value={editDraft}
                                          onChange={(e) => {
                                            setEditDraft(e.target.value);
                                            setEditActionError('');
                                          }}
                                          placeholder="Enter replacement value manually or refine suggestion..."
                                          className="min-w-[220px] flex-1 rounded-lg border border-sky-300 bg-white px-3 py-1.5 font-mono text-xs text-[#101828] focus:border-sky-500 focus:outline-none"
                                        />
                                        <button
                                          type="button"
                                          disabled={isBusy || !editDraft.trim()}
                                          onClick={() =>
                                            handleAction(
                                              item.id,
                                              'propose_correction',
                                              editDraft.trim(),
                                              {
                                                target_column_override: editTargetCol || null,
                                                suggestion_source: 'Manual Entry',
                                                trust_tier: 'manual',
                                              }
                                            )
                                          }
                                          className="inline-flex items-center gap-1 rounded-lg bg-emerald-600 px-3 py-1.5 text-xs font-semibold text-white hover:bg-emerald-700 disabled:opacity-50"
                                        >
                                          <Check className="h-3.5 w-3.5" />
                                          {isBusy ? 'Validating...' : 'Save Custom Value'}
                                        </button>
                                        <button
                                          type="button"
                                          disabled={isBusy}
                                          onClick={() =>
                                            handleAction(item.id, 'set_missing', null, {
                                              target_column_override: editTargetCol || null,
                                            })
                                          }
                                          className="inline-flex items-center gap-1 rounded-lg border border-slate-300 bg-white px-3 py-1.5 text-xs font-semibold text-[#101828] hover:bg-slate-50"
                                        >
                                          <Eraser className="h-3.5 w-3.5" />
                                          Set Null
                                        </button>
                                        <button
                                          type="button"
                                          disabled={isBusy}
                                          onClick={() => setEditingId(null)}
                                          className="rounded-lg border border-slate-200 bg-white px-2.5 py-1.5 text-xs font-semibold text-ink-muted hover:bg-slate-50"
                                        >
                                          Cancel
                                        </button>
                                      </div>

                                      {editActionError && (
                                        <div className="rounded-lg border border-rose-200 bg-rose-50 px-3 py-2 text-[11px] font-medium text-rose-800">
                                          {editActionError}
                                        </div>
                                      )}
                                    </div>
                                  </div>
                                </td>
                              </tr>
                            )}
                          </React.Fragment>
                        );
                      })}
                    </tbody>
                  </table>
                </div>
              </div>
            );
          })}
        </div>
      )}
    </div>
  );
}
