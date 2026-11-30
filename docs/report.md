# Simulating an election day at one polling station: report (draft)

All numbers below come from `results/final/` (30 paired replications, seed 1, scenario `S7_full`,
reproduced with `uv run python -m electoral.experiments final --reps 30 --seed 1 --out results/final`,
regenerated on the code at the commit that added the event-completeness fixes; the result does not
depend on the worker count).
Intervals are 95%. Parameters tagged *placeholder* are assumptions, not data (see
`docs/distributions.md`); no real INE casilla data is built in yet (section 7).

## 1. Problem and process

One casilla, 08:00 to 18:00. Voters arrive, queue for verification of the nominal list, go to a
booth, deposit the ballot in the urn. After closing the board counts the ballots, fills the acta,
posts the results and the acta enters PREP (digitize, transmit, capture, verify and publish). The
model (Mesa, one tick = one simulated second) covers every stage (`specs/04`).

## 2. Agents and rules

Two agent types (`specs/01`). **Voter**: patience, civic disposition, priority attributes, a
retry budget; rules V1 balk on arrival (logistic utility of the estimated wait against patience),
V2 lane choice, V3 reneging with a sunk-investment gain, V4 courtesy (a priority voter is offered
the place ahead, through three messages), V5 jockeying between lanes, V6 retry, V7 answer to a
recruitment call. **Official**: seven board members (presidente, secretario, two escrutadores,
three suplentes) plus electors recruited from the queue; skill, fatigue, breaks, the replacement
chain for absent or late members, adaptive opening and closing of desks with hysteresis, incident
handling. Agents communicate over a message bus (`ANNOUNCE_WAIT`, `REQUEST_BREAK`,
`REQUEST_HELP`, `OPEN_DESK`, `YIELD_OFFER`, `RECRUIT_CALL`, `EVACUATE`, `DELIVER_ACTA`, ...), and a
notice board that voters read. In the 30 replications a day averages 190 messages.

## 3. Random events

Five discrete random events during voting (absence and lateness with replacement and
recruitment, nominal-list stall, booth incident, crowd surge) plus two after the vote (count
discrepancy with recount, PREP transmission failure with retries and fallback) and the earthquake
as the external event (`specs/02`). Each draws its schedule from its own random stream, so
disabling one leaves the others unchanged (paired ablations). A typical day has 1.9 stalls
(CI 1.4 to 2.4), 2.5 booth incidents, 2.0 surges and an earthquake in 53% of days.

## 4. Distributions

See `docs/distributions.md`: every stochastic component with the mechanism that justifies it (CLT,
memorylessness, positivity and skew, boundedness) and whether the parameter is data or a
placeholder. Validation is by moment and Kolmogorov-Smirnov tests (`tests/test_distributions.py`),
occurrence-frequency tests and the sensitivity analysis below.

## 5. Experiments and findings

Baseline `S7_full`, 150 voters: mean time in station 862 s (836 to 887), 28.1% abandon
(25.9 to 30.3), 63.7% vote, p90 verification wait 415 s, overrun 336 s (149 to 524), PREP delay
2308 s (2110 to 2505). The estimator `p_hat` = 0.506 (0.489 to 0.522) for a true 0.5.

1. **Bottleneck.** Booth utilization is 0.56, verification 0.48, urn 0.11 (`F5`). The booth is the
   busiest resource; the urn is far from saturation. Utilization is over desk-open time.
2. **Random events (`F7`, `ablation_events`).** Paired difference "event off minus full":
   *crowd surges* are the only event whose effect passes the criterion of `specs/02` section 8
   (interval excludes zero and at least 5% of the full mean): without surges the abandonment rate
   falls by 0.040, the p90 verification wait by 48 s, the overrun by 178 s, and 8.6 fewer voters vote
   (more voters arrive with surges). Stalls, booth incidents, absences and the earthquake have
   effects whose intervals include zero at 30 replications (for example, no stalls: overrun
   -115 s). Count discrepancy and PREP failure change only the PREP delay (-17 s and 0 s of
   2308 s), under the 5% bar. **So only one of the seven events is significant by the stated rule.**
   The system is lightly loaded outside the opening rush, so single incidents of a few minutes are
   absorbed. This is reported as found: the rates are placeholders, and raising them to make the
   events "significant" would need a justification we do not have.
3. **Autonomy rules (`F9`, `ablation_features`, off minus full).** Reneging has a large effect:
   without it abandonment falls 0.15 but the p90 verification wait rises 172 s and the mean
   time in station rises 771 s, because voters who would have left stay queued. The notice board
   shortens the mean time in station by 59 s and, without it, abandonment is 0.03 higher (it helps
   voters decide whether to stay). Retrying raises mean time in station by 146 s
   (retried voters stay longer). Jockeying lowers the p90 wait by 30 s. Adaptive staffing *raises*
   the p90 wait by 34 s when on (off minus full is -34 s): with a floor of two open desks it also
   closes desks in quiet periods, so it economizes staff rather than shortening queues.
   Courtesy has no measurable system effect at this scale (it moves two adjacent voters).
4. **Earthquake (`F8`, `policies`, demo day with the earthquake at minute 120).** Return rate:
   coin 0.55, utility 0.58 (restart) and 0.63 (continue stage). Continuing the stage gives
   1.2 more votes than restarting under the coin model, and 1.8 more under utility+continue than the
   coin+restart reference (both intervals exclude zero); the overrun does not differ significantly.
5. **Robustness (`F12`).** The mean time in station is most sensitive to `p_doc_valid` (-131 to
   +85 s for a 25% change), the booth service time (-99 to +89 s), the balk tolerance and the stage
   patience gain; event rates matter much less (surge rate up to 17 s). Conclusions that depend on
   patience parameters are therefore soft; the ranking of the bottleneck is not.
6. **Estimation.** `p_hat` over replications is unbiased (0.506 against 0.5). With the count and
   PREP phases on, the published tally equals the true tally unless a transcription error is
   undetected (probability 0.02 times 0.2 per day); `tests/test_postvote.py` checks both paths.
7. **Limits.** Waits and abandonment are not validated against real data. Arrival profile,
   service times, patience and every event rate are placeholders. A minor earthquake still evacuates
   everyone. Officials leave and return instantly. The model has two parties unless a profile
   supplies `vote_shares`.

## 6. How to reproduce

`uv sync --group analysis`, then `uv run python -m electoral.experiments final --reps 30 --seed 1
--out results/final` (about five minutes with `--workers 4`). Single commands: `replicate`, `ablate
--events all`, `ablate --features all`, `sensitivity`, `policies`, `figures`, `register`.

## 7. Data and calibration

The pipeline exists but no real casilla has been chosen: `tools/build_profile.py` builds a profile
(`n_voters` = real votes, `vote_shares`, `p_null`, validation targets) from a PREP casilla CSV that
a human downloads and whose column names a human confirms (`data/prep_columns.json` holds
placeholder names). `tools/fit_prep_delay.py` fits the PREP delay (lognormal against gamma by AIC).
`S8_calibrated` and `GET /sim/validation` appear once `data/profiles/calibrated.json` exists. The
card compares votes cast, null rate, vote shares, turnout and the PREP delay with the real casilla,
and states that queue waits and abandonment are **not** validated (no real data for them). Until a
profile is built this report makes no claim about a real casilla; the tests use synthetic fixtures
only.
