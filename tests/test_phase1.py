"""Phase 1 tests for immunemodel — 55+ tests covering all core classes."""
from __future__ import annotations

import math
import pytest
import numpy as np

from immunemodel import (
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


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def make_epitope(
    epitope_id: str = "EP1",
    sequence: str = "ACDEFGHIK",
    mhc_class: str = "I",
    affinity_nm: float = 10.0,
    is_b_cell: bool = False,
    is_t_cell: bool = True,
) -> AntigenEpitope:
    return AntigenEpitope(
        epitope_id=epitope_id,
        sequence=sequence,
        mhc_class=mhc_class,
        predicted_binding_affinity_nm=affinity_nm,
        is_b_cell=is_b_cell,
        is_t_cell=is_t_cell,
    )


def make_candidate(
    name: str = "TestVax",
    vaccine_type: VaccineType = VaccineType.SUBUNIT,
    n_strong_t: int = 3,
    n_weak: int = 0,
    adjuvant: AdjuvantType = AdjuvantType.NONE,
    route: ImmunizationRoute = ImmunizationRoute.INTRAMUSCULAR,
    doses: int = 2,
) -> VaccineCandidate:
    epitopes = [make_epitope(f"EP{i}", affinity_nm=10.0, is_b_cell=False, is_t_cell=True) for i in range(n_strong_t)]
    epitopes += [make_epitope(f"WK{i}", affinity_nm=500.0, is_b_cell=False, is_t_cell=False) for i in range(n_weak)]
    return VaccineCandidate(
        name=name,
        vaccine_type=vaccine_type,
        epitopes=epitopes,
        adjuvant=adjuvant,
        route=route,
        doses=doses,
    )


# ---------------------------------------------------------------------------
# AntigenEpitope tests
# ---------------------------------------------------------------------------

class TestAntigenEpitope:
    def test_strong_binder_below_50(self):
        ep = make_epitope(affinity_nm=49.9)
        assert ep.is_strong_binder is True

    def test_strong_binder_at_50_is_false(self):
        ep = make_epitope(affinity_nm=50.0)
        assert ep.is_strong_binder is False

    def test_strong_binder_above_50(self):
        ep = make_epitope(affinity_nm=100.0)
        assert ep.is_strong_binder is False

    def test_strong_binder_very_low(self):
        ep = make_epitope(affinity_nm=1.0)
        assert ep.is_strong_binder is True

    def test_b_cell_flag(self):
        ep = make_epitope(is_b_cell=True)
        assert ep.is_b_cell is True

    def test_t_cell_flag_default(self):
        ep = make_epitope()
        assert ep.is_t_cell is True

    def test_mhc_class_stored(self):
        ep = make_epitope(mhc_class="II")
        assert ep.mhc_class == "II"

    def test_epitope_id_stored(self):
        ep = make_epitope(epitope_id="MYEP")
        assert ep.epitope_id == "MYEP"

    def test_sequence_stored(self):
        ep = make_epitope(sequence="PEPTIDE")
        assert ep.sequence == "PEPTIDE"

    def test_affinity_stored(self):
        ep = make_epitope(affinity_nm=25.0)
        assert ep.predicted_binding_affinity_nm == 25.0


# ---------------------------------------------------------------------------
# ImmunogenicityScorer tests
# ---------------------------------------------------------------------------

class TestImmunogenicityScorer:
    def setup_method(self):
        self.scorer = ImmunogenicityScorer()

    def test_empty_epitopes_returns_zero(self):
        assert self.scorer.epitope_score([]) == 0.0

    def test_single_strong_binder(self):
        ep = make_epitope(affinity_nm=10.0, is_t_cell=True)
        score = self.scorer.epitope_score([ep])
        assert score > 0.0

    def test_strong_binders_give_higher_score_than_weak(self):
        strong = [make_epitope(f"S{i}", affinity_nm=5.0, is_t_cell=True) for i in range(3)]
        weak = [make_epitope(f"W{i}", affinity_nm=1000.0, is_t_cell=False) for i in range(3)]
        assert self.scorer.epitope_score(strong) > self.scorer.epitope_score(weak)

    def test_score_capped_at_100(self):
        epitopes = [make_epitope(f"E{i}", affinity_nm=1.0, is_b_cell=True, is_t_cell=True) for i in range(20)]
        assert self.scorer.epitope_score(epitopes) <= 100.0

    def test_score_non_negative(self):
        epitopes = [make_epitope(affinity_nm=5000.0, is_b_cell=False, is_t_cell=False)]
        assert self.scorer.epitope_score(epitopes) >= 0.0

    def test_b_cell_coverage_increases_score(self):
        no_b = [make_epitope(f"T{i}", affinity_nm=10.0, is_b_cell=False, is_t_cell=True) for i in range(3)]
        with_b = [make_epitope(f"B{i}", affinity_nm=10.0, is_b_cell=True, is_t_cell=True) for i in range(3)]
        assert self.scorer.epitope_score(with_b) > self.scorer.epitope_score(no_b)

    def test_adjuvant_ranking_as01b_greater_than_alum(self):
        assert self.scorer.adjuvant_multiplier(AdjuvantType.AS01B) > self.scorer.adjuvant_multiplier(AdjuvantType.ALUM)

    def test_adjuvant_ranking_alum_greater_than_none(self):
        assert self.scorer.adjuvant_multiplier(AdjuvantType.ALUM) > self.scorer.adjuvant_multiplier(AdjuvantType.NONE)

    def test_adjuvant_ranking_cfa_highest(self):
        all_adj = list(AdjuvantType)
        cfa_mult = self.scorer.adjuvant_multiplier(AdjuvantType.CFA)
        for adj in all_adj:
            if adj != AdjuvantType.CFA:
                assert cfa_mult >= self.scorer.adjuvant_multiplier(adj)

    def test_adjuvant_none_is_1(self):
        assert self.scorer.adjuvant_multiplier(AdjuvantType.NONE) == 1.0

    def test_adjuvant_as03_between_as01b_and_mf59(self):
        assert (
            self.scorer.adjuvant_multiplier(AdjuvantType.AS01B)
            > self.scorer.adjuvant_multiplier(AdjuvantType.AS03)
            > self.scorer.adjuvant_multiplier(AdjuvantType.MF59)
        )

    def test_route_im_is_1(self):
        assert self.scorer.route_modifier(ImmunizationRoute.INTRAMUSCULAR) == 1.0

    def test_route_id_higher_than_im(self):
        assert (
            self.scorer.route_modifier(ImmunizationRoute.INTRADERMAL)
            > self.scorer.route_modifier(ImmunizationRoute.INTRAMUSCULAR)
        )

    def test_route_oral_lowest(self):
        all_routes = list(ImmunizationRoute)
        oral_mod = self.scorer.route_modifier(ImmunizationRoute.ORAL)
        for route in all_routes:
            assert self.scorer.route_modifier(route) >= oral_mod

    def test_route_sc_less_than_im(self):
        assert (
            self.scorer.route_modifier(ImmunizationRoute.SUBCUTANEOUS)
            < self.scorer.route_modifier(ImmunizationRoute.INTRAMUSCULAR)
        )

    def test_route_intranasal_value(self):
        assert self.scorer.route_modifier(ImmunizationRoute.INTRANASAL) == pytest.approx(0.7)


# ---------------------------------------------------------------------------
# TiterKineticModel tests
# ---------------------------------------------------------------------------

class TestTiterKineticModel:
    def test_titer_at_day_0_equals_peak(self):
        model = TiterKineticModel(peak_titer=100.0)
        assert model.titer_at(0) == pytest.approx(100.0)

    def test_titer_decreases_over_time(self):
        model = TiterKineticModel(peak_titer=100.0)
        assert model.titer_at(10) < model.titer_at(0)
        assert model.titer_at(30) < model.titer_at(10)
        assert model.titer_at(100) < model.titer_at(30)

    def test_titer_positive_for_long_time(self):
        model = TiterKineticModel(peak_titer=1000.0)
        assert model.titer_at(365) > 0.0

    def test_titer_long_lived_fraction(self):
        model = TiterKineticModel(peak_titer=100.0, half_life_short_days=1.0, long_lived_fraction=0.2)
        # After many short half-lives, mostly long-lived component remains
        assert model.titer_at(100) < 100.0 * 0.2 + 0.5  # upper bound

    def test_days_above_threshold_returns_int(self):
        model = TiterKineticModel(peak_titer=100.0)
        result = model.days_above_threshold(threshold=10.0)
        assert isinstance(result, int)

    def test_days_above_threshold_high_peak(self):
        model = TiterKineticModel(peak_titer=1000.0)
        days = model.days_above_threshold(threshold=10.0)
        assert days > 0

    def test_days_above_threshold_zero_peak(self):
        model = TiterKineticModel(peak_titer=0.0)
        days = model.days_above_threshold(threshold=10.0)
        assert days == 0

    def test_days_above_threshold_respects_max_days(self):
        model = TiterKineticModel(peak_titer=1e9, half_life_long_days=10000.0, half_life_short_days=10000.0)
        days = model.days_above_threshold(threshold=10.0, max_days=100)
        assert days <= 100

    def test_seroprotection_duration_calls_days_above(self):
        model = TiterKineticModel(peak_titer=100.0)
        sp = model.seroprotection_duration(threshold=10.0)
        dt = model.days_above_threshold(threshold=10.0)
        assert sp == float(dt)

    def test_seroprotection_duration_default_threshold(self):
        model = TiterKineticModel(peak_titer=500.0)
        sp = model.seroprotection_duration()
        assert sp >= 0.0

    def test_custom_half_lives(self):
        model1 = TiterKineticModel(peak_titer=100.0, half_life_short_days=7.0)
        model2 = TiterKineticModel(peak_titer=100.0, half_life_short_days=28.0)
        # model2 has longer short half-life → higher titer at day 14
        assert model2.titer_at(14) > model1.titer_at(14)


# ---------------------------------------------------------------------------
# VaccineCandidate tests
# ---------------------------------------------------------------------------

class TestVaccineCandidate:
    def test_basic_score_is_float(self):
        cand = make_candidate()
        assert isinstance(cand.immunogenicity_score(), float)

    def test_score_non_negative(self):
        cand = make_candidate(n_strong_t=0, n_weak=3)
        assert cand.immunogenicity_score() >= 0.0

    def test_score_at_most_100(self):
        cand = make_candidate(n_strong_t=20)
        assert cand.immunogenicity_score() <= 100.0

    def test_more_doses_increases_score(self):
        cand1 = make_candidate(doses=1)
        cand2 = make_candidate(doses=3)
        assert cand2.immunogenicity_score() >= cand1.immunogenicity_score()

    def test_adjuvant_increases_score(self):
        cand_none = make_candidate(adjuvant=AdjuvantType.NONE)
        cand_as01b = make_candidate(adjuvant=AdjuvantType.AS01B)
        assert cand_as01b.immunogenicity_score() >= cand_none.immunogenicity_score()

    def test_route_affects_score(self):
        cand_im = make_candidate(route=ImmunizationRoute.INTRAMUSCULAR)
        cand_oral = make_candidate(route=ImmunizationRoute.ORAL)
        assert cand_im.immunogenicity_score() > cand_oral.immunogenicity_score()

    def test_intradermal_higher_than_im(self):
        # Use 1 strong epitope so score doesn't cap at 100
        cand_im = make_candidate(n_strong_t=1, route=ImmunizationRoute.INTRAMUSCULAR)
        cand_id = make_candidate(n_strong_t=1, route=ImmunizationRoute.INTRADERMAL)
        assert cand_id.immunogenicity_score() > cand_im.immunogenicity_score()

    def test_no_epitopes_gives_zero(self):
        cand = VaccineCandidate(name="Empty", vaccine_type=VaccineType.SUBUNIT, epitopes=[])
        assert cand.immunogenicity_score() == 0.0

    def test_name_stored(self):
        cand = make_candidate(name="MyVax")
        assert cand.name == "MyVax"

    def test_vaccine_type_stored(self):
        cand = make_candidate(vaccine_type=VaccineType.MRNA)
        assert cand.vaccine_type == VaccineType.MRNA


# ---------------------------------------------------------------------------
# ClinicalTrialSimulator tests
# ---------------------------------------------------------------------------

class TestClinicalTrialSimulator:
    def setup_method(self):
        self.sim = ClinicalTrialSimulator()

    def _good_candidate(self) -> VaccineCandidate:
        return make_candidate(n_strong_t=5, adjuvant=AdjuvantType.AS01B, doses=3)

    def test_seroconversion_rate_in_range(self):
        cand = self._good_candidate()
        rate = self.sim.seroconversion_rate(cand, n=50)
        assert 0.0 <= rate <= 1.0

    def test_seroconversion_rate_type_float(self):
        cand = self._good_candidate()
        rate = self.sim.seroconversion_rate(cand, n=50)
        assert isinstance(rate, float)

    def test_seroconversion_no_epitopes(self):
        cand = VaccineCandidate(name="Empty", vaccine_type=VaccineType.SUBUNIT, epitopes=[])
        rate = self.sim.seroconversion_rate(cand, n=50, threshold=10.0)
        assert rate == pytest.approx(0.0)

    def test_seroconversion_good_candidate_above_zero(self):
        cand = self._good_candidate()
        rate = self.sim.seroconversion_rate(cand, n=100)
        assert rate > 0.0

    def test_gmt_positive(self):
        cand = self._good_candidate()
        gmt = self.sim.geometric_mean_titer(cand, n=50)
        assert gmt > 0.0

    def test_gmt_type_float(self):
        cand = self._good_candidate()
        gmt = self.sim.geometric_mean_titer(cand, n=50)
        assert isinstance(gmt, float)

    def test_gmt_good_candidate_reasonable(self):
        cand = self._good_candidate()
        gmt = self.sim.geometric_mean_titer(cand, n=100, day=28)
        # Should be positive finite number
        assert math.isfinite(gmt)
        assert gmt > 0.0

    def test_seroconversion_reproducible_with_seed(self):
        cand = self._good_candidate()
        r1 = self.sim.seroconversion_rate(cand, n=100)
        r2 = self.sim.seroconversion_rate(cand, n=100)
        assert r1 == pytest.approx(r2)


# ---------------------------------------------------------------------------
# VaccinePortfolio tests
# ---------------------------------------------------------------------------

class TestVaccinePortfolio:
    def test_empty_portfolio_best_is_none(self):
        portfolio = VaccinePortfolio()
        assert portfolio.best_candidate() is None

    def test_add_candidate(self):
        portfolio = VaccinePortfolio()
        cand = make_candidate("A")
        portfolio.add(cand)
        assert len(portfolio.candidates) == 1

    def test_rank_sorted_descending(self):
        portfolio = VaccinePortfolio()
        portfolio.add(make_candidate("Low", n_strong_t=0, n_weak=2))
        portfolio.add(make_candidate("High", n_strong_t=5, adjuvant=AdjuvantType.AS01B))
        ranked = portfolio.rank_by_immunogenicity()
        assert ranked[0][1] >= ranked[1][1]

    def test_rank_returns_list_of_tuples(self):
        portfolio = VaccinePortfolio()
        portfolio.add(make_candidate("A"))
        ranked = portfolio.rank_by_immunogenicity()
        assert isinstance(ranked, list)
        assert isinstance(ranked[0], tuple)
        assert len(ranked[0]) == 2

    def test_best_candidate_is_first_ranked(self):
        portfolio = VaccinePortfolio()
        low = make_candidate("Low", n_strong_t=0, n_weak=2)
        high = make_candidate("High", n_strong_t=5, adjuvant=AdjuvantType.AS01B)
        portfolio.add(low)
        portfolio.add(high)
        best = portfolio.best_candidate()
        ranked = portfolio.rank_by_immunogenicity()
        assert best is ranked[0][0]

    def test_by_type_filters_correctly(self):
        portfolio = VaccinePortfolio()
        mrna = make_candidate("mRNA1", vaccine_type=VaccineType.MRNA)
        subunit = make_candidate("Sub1", vaccine_type=VaccineType.SUBUNIT)
        portfolio.add(mrna)
        portfolio.add(subunit)
        mrna_list = portfolio.by_type(VaccineType.MRNA)
        assert len(mrna_list) == 1
        assert mrna_list[0].vaccine_type == VaccineType.MRNA

    def test_by_type_empty_when_none_match(self):
        portfolio = VaccinePortfolio()
        portfolio.add(make_candidate(vaccine_type=VaccineType.SUBUNIT))
        assert portfolio.by_type(VaccineType.MRNA) == []

    def test_rank_multiple_candidates(self):
        portfolio = VaccinePortfolio()
        for i in range(5):
            portfolio.add(make_candidate(f"V{i}", n_strong_t=i))
        ranked = portfolio.rank_by_immunogenicity()
        assert len(ranked) == 5
        scores = [s for _, s in ranked]
        assert scores == sorted(scores, reverse=True)

    def test_best_single_candidate(self):
        portfolio = VaccinePortfolio()
        cand = make_candidate("Only")
        portfolio.add(cand)
        assert portfolio.best_candidate() is cand

    def test_portfolio_default_empty(self):
        portfolio = VaccinePortfolio()
        assert portfolio.candidates == []
