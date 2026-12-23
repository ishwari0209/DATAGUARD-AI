/**
 * Canonical suggestion status definitions matching the DataGuard AI backend.
 * Actionable suggestions still require user decision or application to a cleaned export.
 * Resolved suggestions (applied, dismissed, rejected, verified, resolved) are excluded
 * from unresolved tab badge counts while remaining preserved in review panels.
 */

export const ACTIONABLE_SUGGESTION_STATUSES = new Set([
  'pending',
  'correction_proposed',
  'approved',
]);

export const RESOLVED_SUGGESTION_STATUSES = new Set([
  'applied',
  'dismissed',
  'rejected',
  'verified',
  'resolved',
]);

export function isActionableSuggestion(suggestion) {
  const status = String(suggestion?.status || '')
    .trim()
    .toLowerCase();
  if (!status || RESOLVED_SUGGESTION_STATUSES.has(status)) {
    return false;
  }
  return ACTIONABLE_SUGGESTION_STATUSES.has(status);
}

export function computeCategoryCounts(suggestions = [], category = null) {
  const items = category
    ? suggestions.filter((s) => s.issue_category === category)
    : suggestions;

  let actionable = 0;
  let pending = 0;
  let correctionProposed = 0;
  let approved = 0;
  let applied = 0;
  let rejected = 0;
  let dismissed = 0;
  let verified = 0;

  for (const s of items) {
    const st = String(s?.status || '')
      .trim()
      .toLowerCase();
    if (isActionableSuggestion(s)) actionable += 1;
    if (st === 'pending') pending += 1;
    else if (st === 'correction_proposed') correctionProposed += 1;
    else if (st === 'approved') approved += 1;
    else if (st === 'applied') applied += 1;
    else if (st === 'rejected') rejected += 1;
    else if (st === 'dismissed') dismissed += 1;
    else if (st === 'verified') verified += 1;
  }

  return {
    total: items.length,
    actionable,
    pending,
    correction_proposed: correctionProposed,
    approved,
    applied,
    rejected,
    dismissed,
    verified,
  };
}

export function computeAllTabCounts(suggestions = []) {
  return {
    all: computeCategoryCounts(suggestions),
    duplicate: computeCategoryCounts(suggestions, 'duplicate'),
    missing_value: computeCategoryCounts(suggestions, 'missing_value'),
    confirmed_rule_violation: computeCategoryCounts(suggestions, 'confirmed_rule_violation'),
    formatting_inconsistency: computeCategoryCounts(suggestions, 'formatting_inconsistency'),
    statistical_anomaly: computeCategoryCounts(suggestions, 'statistical_anomaly'),
  };
}
