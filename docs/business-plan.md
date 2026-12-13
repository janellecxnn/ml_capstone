# Business plan (one page)

## Problem

Small and mid-sized fintechs and payment providers in Southeast Asia process card and wallet payments but
can't afford a fraud data-science team. They rely on hand-written rules ("block anything over $1,000 at night").
Those rules either miss fraud or block good customers, and they can't say *why* a transaction was stopped,
which analysts and regulators increasingly expect.

## Product

A fraud-scoring API with an analyst dashboard:
- **One API call per transaction** returns a score, a decision and the top three reasons, in under 300 ms.
- **Explainable**: every decision lists the features that drove it (SHAP), ready for an analyst or an audit.
- **Review queue**: analysts label flagged transactions. Those labels become training data for a model
  tuned to the client's own customers.
- **Monitoring**: latency, flag rate and score drift, so the client knows when the model needs retraining.
- **Tunable thresholds** based on the client's own costs (value of a missed fraud vs cost of a review).

Proof point: on unseen test months the model catches **99.5% of fraud while flagging 1.7% of transactions**, and
cuts fraud cost by **98.4%** compared with no screening (synthetic data, see the README). Scores are calibrated
probabilities, so a client can set thresholds from its own costs.

## Target customers

1. **Payment gateways and PSPs** serving SME merchants (Singapore, Malaysia, Indonesia, Vietnam, Philippines)
2. **Digital wallets, BNPL and neobanks** in their first years of growth, before they build in-house risk teams
3. **E-commerce platforms** that take card payments directly

Entry point: Singapore, where MAS's FEAT principles (fairness, ethics, accountability, transparency) for
AI in finance make explainability a selling point, then expand to the region through gateway partnerships.

## Pricing

| Tier | Price | Includes |
|---|---|---|
| Free | $0 | 10,000 predictions / month, dashboard, shared model |
| Growth | $1.50 per 1,000 predictions (first 1M / month), volume discounts after | SLA 99.5%, alerts, custom thresholds |
| Enterprise | Annual contract | Model retrained on the client's labelled data, dedicated deployment in the client's cloud region, support |

Illustration: a wallet doing 2M transactions a month pays about $3,000 a month on Growth. If it blocks even a
small share of fraud that its rules miss today, that pays for itself.

## Competition

| Type | Examples | Our angle |
|---|---|---|
| Built into payment platforms | Stripe Radar, Adyen RevenueProtect | Only for merchants on that platform; we work with any gateway |
| Enterprise fraud vendors | Featurespace, Feedzai, SAS | Long sales cycles and enterprise pricing; we're self-serve with a free tier |
| Fraud APIs for fintechs | SEON, Sardine | Closest competitors. We differentiate on per-decision explanations, SEA focus and transparent per-call pricing |
| In-house rules | Spreadsheets, rules engines | We keep their rules as a fallback and add a learned model on top |

## How it scales

- **Technically:** the API is stateless. Add containers behind a load balancer. Card history moves from
  MongoDB to a low-latency store (e.g. Redis) for high volumes. Scoring takes about 40 ms today on one small
  instance.
- **Models:** one shared model to start. Per-client models once a client has enough labelled data from the
  review queue. Automatic retraining when PSI drift crosses a threshold.
- **Go-to-market:** partner with gateways that resell us to their merchants, so one integration brings many
  customers.

## Risks

- **Synthetic training data**: the real model must be retrained on each client's data. The review queue and
  label endpoint are built for that.
- **Data privacy (PDPA)**: process only the fields needed, mask card numbers, and offer in-region hosting.
- **Access control**: the demo uses one shared API key. A product needs per-client keys, rate limits and audit
  logs.
- **Trust**: start in "shadow mode" (scores logged but not acted on) so clients can compare with their rules
  before switching on blocking.
