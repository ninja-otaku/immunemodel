"""immunemodel — Vaccine immunogenicity scoring and antibody titer kinetics modeling."""

from immunemodel.core import (
    AdjuvantType,
    AntigenEpitope,
    ClinicalTrialSimulator,
    ImmunizationRoute,
    ImmunogenicityScorer,
    TiterKineticModel,
    VaccineCandidate,
    VaccinePortfolio,
    VaccineType,
)

__version__ = "0.1.0"
__all__ = [
    "AdjuvantType",
    "AntigenEpitope",
    "ClinicalTrialSimulator",
    "ImmunizationRoute",
    "ImmunogenicityScorer",
    "TiterKineticModel",
    "VaccineCandidate",
    "VaccinePortfolio",
    "VaccineType",
]
