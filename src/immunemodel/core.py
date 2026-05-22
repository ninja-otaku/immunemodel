from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
import math
import numpy as np


class AdjuvantType(Enum):
    NONE = "none"
    ALUM = "alum"
    AS01B = "as01b"
    AS03 = "as03"
    MF59 = "mf59"
    CFA = "cfa"


class VaccineType(Enum):
    LIVE_ATTENUATED = "live_attenuated"
    INACTIVATED = "inactivated"
    SUBUNIT = "subunit"
    MRNA = "mrna"
    VIRAL_VECTOR = "viral_vector"
    VLP = "vlp"
    TOXOID = "toxoid"


class ImmunizationRoute(Enum):
    INTRAMUSCULAR = "intramuscular"
    SUBCUTANEOUS = "subcutaneous"
    INTRADERMAL = "intradermal"
    ORAL = "oral"
    INTRANASAL = "intranasal"


@dataclass
class AntigenEpitope:
    epitope_id: str
    sequence: str
    mhc_class: str
    predicted_binding_affinity_nm: float
    is_b_cell: bool = False
    is_t_cell: bool = True

    @property
    def is_strong_binder(self) -> bool:
        return self.predicted_binding_affinity_nm < 50.0


class ImmunogenicityScorer:
    def epitope_score(self, epitopes: list[AntigenEpitope]) -> float:
        n = len(epitopes)
        if n == 0:
            return 0.0
        n_strong = sum(1 for ep in epitopes if ep.is_strong_binder)
        b_cov = sum(1 for ep in epitopes if ep.is_b_cell) / max(n, 1)
        t_cov = sum(1 for ep in epitopes if ep.is_t_cell) / max(n, 1)
        affinity_score = float(np.mean([100.0 / (1.0 + ep.predicted_binding_affinity_nm / 50.0) for ep in epitopes]))
        score = n_strong * 10 + b_cov * 30 + t_cov * 30 + affinity_score * 0.3
        return min(100.0, score)

    def adjuvant_multiplier(self, adjuvant: AdjuvantType) -> float:
        multipliers = {
            AdjuvantType.NONE: 1.0,
            AdjuvantType.ALUM: 1.3,
            AdjuvantType.AS01B: 2.0,
            AdjuvantType.AS03: 1.7,
            AdjuvantType.MF59: 1.5,
            AdjuvantType.CFA: 2.5,
        }
        return multipliers[adjuvant]

    def route_modifier(self, route: ImmunizationRoute) -> float:
        modifiers = {
            ImmunizationRoute.INTRAMUSCULAR: 1.0,
            ImmunizationRoute.SUBCUTANEOUS: 0.9,
            ImmunizationRoute.INTRADERMAL: 1.1,
            ImmunizationRoute.ORAL: 0.5,
            ImmunizationRoute.INTRANASAL: 0.7,
        }
        return modifiers[route]


@dataclass
class TiterKineticModel:
    peak_titer: float
    half_life_short_days: float = 14.0
    half_life_long_days: float = 365.0
    long_lived_fraction: float = 0.2

    def titer_at(self, days: float) -> float:
        ln2 = math.log(2)
        long_component = self.long_lived_fraction * self.peak_titer * math.exp(-days * ln2 / self.half_life_long_days)
        short_component = (1 - self.long_lived_fraction) * self.peak_titer * math.exp(
            -days * ln2 / self.half_life_short_days
        )
        return long_component + short_component

    def days_above_threshold(self, threshold: float, max_days: int = 730) -> int:
        for day in range(max_days + 1):
            if self.titer_at(day) < threshold:
                return day
        return max_days

    def seroprotection_duration(self, threshold: float = 10.0) -> float:
        return float(self.days_above_threshold(threshold))


_scorer = ImmunogenicityScorer()


@dataclass
class VaccineCandidate:
    name: str
    vaccine_type: VaccineType
    epitopes: list[AntigenEpitope] = field(default_factory=list)
    adjuvant: AdjuvantType = AdjuvantType.NONE
    route: ImmunizationRoute = ImmunizationRoute.INTRAMUSCULAR
    doses: int = 2
    dose_interval_days: int = 21

    def immunogenicity_score(self) -> float:
        base = _scorer.epitope_score(self.epitopes)
        adj_mult = _scorer.adjuvant_multiplier(self.adjuvant)
        route_mod = _scorer.route_modifier(self.route)
        score = base * adj_mult * route_mod * (1 + 0.2 * (self.doses - 1))
        return min(100.0, max(0.0, score))


class ClinicalTrialSimulator:
    def seroconversion_rate(
        self,
        candidate: VaccineCandidate,
        n: int = 100,
        threshold: float = 10.0,
    ) -> float:
        np.random.seed(42)
        score = candidate.immunogenicity_score()
        count = 0
        for _ in range(n):
            individual_score = score * np.random.normal(1.0, 0.3)
            peak_titer = max(0.0, individual_score)
            model = TiterKineticModel(peak_titer=peak_titer)
            if model.titer_at(28) > threshold:
                count += 1
        return count / n

    def geometric_mean_titer(
        self,
        candidate: VaccineCandidate,
        n: int = 100,
        day: int = 28,
    ) -> float:
        np.random.seed(42)
        score = candidate.immunogenicity_score()
        log_titers = []
        for _ in range(n):
            individual_score = score * np.random.normal(1.0, 0.3)
            peak_titer = max(0.0, individual_score)
            model = TiterKineticModel(peak_titer=peak_titer)
            titer = model.titer_at(day)
            log_titers.append(math.log(titer + 1e-10))
        return math.exp(float(np.mean(log_titers)))


@dataclass
class VaccinePortfolio:
    candidates: list[VaccineCandidate] = field(default_factory=list)

    def add(self, candidate: VaccineCandidate) -> None:
        self.candidates.append(candidate)

    def rank_by_immunogenicity(self) -> list[tuple[VaccineCandidate, float]]:
        ranked = [(c, c.immunogenicity_score()) for c in self.candidates]
        return sorted(ranked, key=lambda x: x[1], reverse=True)

    def best_candidate(self) -> VaccineCandidate | None:
        if not self.candidates:
            return None
        ranked = self.rank_by_immunogenicity()
        return ranked[0][0]

    def by_type(self, vt: VaccineType) -> list[VaccineCandidate]:
        return [c for c in self.candidates if c.vaccine_type == vt]
