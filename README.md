# immunemodel

**Vaccine immunogenicity scoring and antibody titer kinetics modeling**

`immunemodel` is a Python library for computational vaccine research. It provides tools to:

- Score antigen epitopes for immunogenicity potential
- Model adjuvant and immunization route effects
- Simulate antibody titer kinetics (peak, decay, seroprotection duration)
- Run in silico clinical trial simulations
- Manage and rank vaccine candidate portfolios

## Installation

```bash
# Core install
pip install immunemodel

# With visualization and data analysis extras
pip install "immunemodel[full]"

# Development
pip install "immunemodel[dev]"
```

## Quick Start

```python
from immunemodel import (
    AntigenEpitope,
    AdjuvantType,
    ImmunizationRoute,
    ImmunogenicityScorer,
    TiterKineticModel,
    VaccineCandidate,
    VaccineType,
    VaccinePortfolio,
    ClinicalTrialSimulator,
)

# Define epitopes
epitopes = [
    AntigenEpitope(
        epitope_id="EP001",
        sequence="SIINFEKL",
        mhc_class="I",
        predicted_binding_affinity_nm=8.5,
        is_b_cell=True,
        is_t_cell=True,
    ),
    AntigenEpitope(
        epitope_id="EP002",
        sequence="YLQPRTFLL",
        mhc_class="I",
        predicted_binding_affinity_nm=22.0,
        is_t_cell=True,
    ),
]

# Check epitope binding strength
for ep in epitopes:
    print(f"{ep.epitope_id}: strong binder = {ep.is_strong_binder}")

# Score immunogenicity
scorer = ImmunogenicityScorer()
score = scorer.epitope_score(epitopes)
print(f"Epitope score: {score:.1f}/100")

# Build a vaccine candidate
candidate = VaccineCandidate(
    name="SubunitVax-AS01B",
    vaccine_type=VaccineType.SUBUNIT,
    epitopes=epitopes,
    adjuvant=AdjuvantType.AS01B,
    route=ImmunizationRoute.INTRAMUSCULAR,
    doses=2,
    dose_interval_days=21,
)
print(f"Immunogenicity score: {candidate.immunogenicity_score():.1f}/100")

# Model antibody titer kinetics
titer_model = TiterKineticModel(
    peak_titer=candidate.immunogenicity_score(),
    half_life_short_days=14.0,
    half_life_long_days=365.0,
    long_lived_fraction=0.2,
)
print(f"Titer at day 28: {titer_model.titer_at(28):.2f}")
print(f"Seroprotection duration: {titer_model.seroprotection_duration(threshold=10.0):.0f} days")

# Simulate a clinical trial
sim = ClinicalTrialSimulator()
rate = sim.seroconversion_rate(candidate, n=1000, threshold=10.0)
gmt = sim.geometric_mean_titer(candidate, n=1000, day=28)
print(f"Seroconversion rate: {rate:.1%}")
print(f"GMT at day 28: {gmt:.1f}")

# Compare candidates in a portfolio
portfolio = VaccinePortfolio()
portfolio.add(candidate)
portfolio.add(VaccineCandidate(
    name="mRNAVax",
    vaccine_type=VaccineType.MRNA,
    epitopes=epitopes,
    adjuvant=AdjuvantType.NONE,
    doses=2,
))

for vax, score in portfolio.rank_by_immunogenicity():
    print(f"  {vax.name}: {score:.1f}")

best = portfolio.best_candidate()
print(f"Best candidate: {best.name}")
```

## API Overview

| Class | Description |
|---|---|
| `AntigenEpitope` | Epitope data with MHC class, affinity, B/T-cell flags |
| `ImmunogenicityScorer` | Score epitope lists; adjuvant/route multipliers |
| `TiterKineticModel` | Biphasic antibody decay model |
| `VaccineCandidate` | Full vaccine definition with immunogenicity scoring |
| `ClinicalTrialSimulator` | Monte Carlo seroconversion and GMT simulation |
| `VaccinePortfolio` | Collection management and ranking |

## License

Apache-2.0
