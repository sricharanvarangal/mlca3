# Methodology and implementation plan

## Data source and prediction point

Use the user-downloaded Zomato Delivery Operations Analytics CSV. Inspect its actual schema before mapping fields because releases may differ. The intended prediction point is order placement. Identifiers, target-derived information, and pickup-time fields are excluded from model inputs. The straight-line Haversine distance is an approximation, not road distance.

## Phase plan

1. **Repository setup:** inspect existing work; establish separate source, data, report, notebook, backend and frontend areas; provide Windows setup steps.
2. **Dataset preparation:** inspect the real CSV; clean types and invalid records; engineer distance and order-time features; save a processed file only from real input; document decisions.
3. **EDA and ML:** analyze actual distributions; build leakage-safe sklearn preprocessing; reserve an untouched test set; compare required regressors, cross-validate/tune on training data, explain errors, and persist actual artifacts.
4. **Backend:** validate request schemas and expose prediction/analytics/history endpoints backed by the saved pipeline.
5. **Frontend:** implement prediction and analytics views connected to the API.
6. **Integration:** run and verify components on Windows with actual trained artifacts.
7. **Academic delivery:** write report and viva content from measured results, with limitations and setup instructions.

## Phase 2 cleaning decisions

- Preserve original headers in inspection output, then normalize header whitespace and case for robust matching.
- Resolve known column spellings case-insensitively, including the target `Time_taken (min)` and common coordinate/time names.
- Convert numeric fields with invalid text becoming missing; report missingness before and after cleaning.
- Drop duplicate rows, records with absent/non-positive target, and records with invalid or out-of-range coordinates because those cannot support the target or distance feature.
- Retain other incomplete predictor fields for later pipeline imputation rather than dropping useful records. Normalize categorical whitespace and treat common blank/null spellings as missing.
- Compute Haversine distance in kilometers from restaurant/customer coordinates. Coordinates representing identical locations yield zero distance.
- Extract order hour from supported 24-hour and 12-hour time strings; derive weekday from the order date and weekend flag. Unparseable times/dates remain missing for later imputation and are reported.
- Define peak hours as 11:00–14:59 and 18:00–21:59, configurable in the preparation function.
- Normalize festival values (`yes`/`1`/`true` and `no`/`0`/`false`) to nullable binary `is_festival`; preserve unknown values as missing.
- Exclude identifiers and pickup time from the engineered model-ready table. No fitting, encoding, scaling, or train/test splitting happens in this phase; those transformations belong in leakage-safe sklearn pipelines in Phase 3.

The cleaning rules are explicit and configurable in code. Review the printed source schema and drop counts when the real file is first run; dataset-specific anomalies may require a documented adjustment.
