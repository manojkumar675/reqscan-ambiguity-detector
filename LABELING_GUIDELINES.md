# Labeling Guidelines: Software Requirement Ambiguity Detection

This document defines the single-label 4-class annotation scheme used to label software requirements in `data/requirements_dataset.csv` and `data/handwritten_test_set.csv`.

Every requirement statement is assigned **one primary label** representing its dominant barrier to verification/engineering implementation. When a single requirement contains multiple distinct issues, it is labeled by the dominant issue under the precedence rules below, and the rule engine (`nlp/ambiguity_rules.py`) reports any secondary issues separately.

---

## Class Definitions & Examples

### 1. `Clear`
**Definition:** A requirement that is **measurable, testable, and unambiguous**. It clearly specifies the acting system or user role, the expected behavior or constraint, any applicable trigger or precondition, and objective acceptance criteria (explicit numeric thresholds, units, named protocols/standards, finite enumerations, or deterministic pass/fail states). Two independent engineers or QA testers reading the statement would agree on how to verify it.

**Examples (5):**
1. *"The system shall refresh the display every 60 seconds."*
   - **Why `Clear`:** Concrete actor (`system`), deterministic action (`refresh the display`), and verifiable cadence (`every 60 seconds`).
2. *"The search results shall be returned no later than 30 seconds after the user has entered the search criteria."*
   - **Why `Clear`:** Explicit trigger (`after the user has entered the search criteria`) and falsifiable upper bound (`<= 30 seconds`).
3. *"Every failed login attempt increments a per-account counter, and five consecutive failures within 15 minutes lock the account for 30 minutes."*
   - **Why `Clear`:** Exact count (`5 consecutive failures`), sliding window (`15 minutes`), and deterministic consequence (`lock the account for 30 minutes`).
4. *"All Protected Health Information stored in PostgreSQL must be encrypted at rest with AES-256-GCM using keys rotated every 90 days."*
   - **Why `Clear`:** Names the exact data scope, cryptographic algorithm (`AES-256-GCM`), and key rotation schedule (`90 days`).
5. *"Uploaded DICOM images exceeding 50 MB or failing CRC-32 verification must be rejected with HTTP status 422 before storage."*
   - **Why `Clear`:** Precise size limit (`50 MB`), checksum standard (`CRC-32`), and verifiable API status code (`422`).

---

### 2. `Vague`
**Definition:** A requirement that relies on **unmeasurable, unquantified, or imprecise scalar/operational terms** (such as *quickly*, *fast*, *efficiently*, *high performance*, *multiple users*, *timely manner*, *acceptable time*, *adequate*, *minimal*, *modest*, *shortly*, *frequently*) where the underlying quality attribute is objective in principle (latency, throughput, memory, concurrency, frequency) but lacks the numeric threshold or measurable bound required to pass/fail a test.

**Examples (5):**
1. *"The product shall respond fast to keep up-to-date data in the display."*
   - **Why `Vague`:** `"fast"` and `"up-to-date"` provide no numeric latency bound or refresh interval.
2. *"The product shall produce search results in an acceptable time."*
   - **Why `Vague`:** `"acceptable time"` is unquantified; 500 ms vs. 15 seconds cannot be decided objectively.
3. *"Staff members shall be able to complete a set of tasks in a timely manner."*
   - **Why `Vague`:** Both `"a set of tasks"` and `"timely manner"` lack concrete counts and time limits.
4. *"The product shall be able to handle a large number of games simultaneously."*
   - **Why `Vague`:** `"large number"` states an unquantified concurrency capacity.
5. *"Search indexing overhead must stay modest during nightly bulk imports."*
   - **Why `Vague`:** `"modest"` is an unquantified resource-usage qualifier (CPU/memory/latency budget missing).

---

### 3. `Subjective`
**Definition:** A requirement whose satisfaction **depends on personal judgment, aesthetic preference, user perception, or non-verifiable opinion** rather than objective physical or system measurement. Common cues include *user-friendly*, *intuitive*, *attractive*, *professional*, *simple*, *convenient*, *modern*, *clean*, *appealing*, *pleasant*, *empathetic*, *polished*, and *naturally understandable*, unless accompanied by a rigorous empirical survey or usability test criterion.

**Examples (5):**
1. *"The system shall have a professional appearance."*
   - **Why `Subjective`:** `"professional appearance"` is entirely a matter of personal/stakeholder taste.
2. *"The system shall be intuitive and self-explanatory."*
   - **Why `Subjective`:** `"intuitive"` and `"self-explanatory"` cannot be verified without defining concrete task completion metrics.
3. *"The website shall be attractive to all audiences and appear fun with bright and vibrant colors."*
   - **Why `Subjective`:** Aesthetic judgments (`attractive`, `fun`, `bright and vibrant`) vary across individuals.
4. *"Error dialogs must sound empathetic rather than overly technical to patients."*
   - **Why `Subjective`:** Tone judgments (`empathetic`, `overly technical`) depend on reader interpretation rather than an objective specification.
5. *"Course authoring screens need an uncluttered layout that instructors enjoy using."*
   - **Why `Subjective`:** `"uncluttered"` and `"enjoy using"` express subjective satisfaction without measurable criteria.

---

### 4. `Incomplete`
**Definition:** A requirement that **omits critical structural elements needed for implementation or testing**—such as a missing trigger condition, undefined actor/role, unspecified boundary/threshold policy, unresolved placeholder (`TBD`, `xxx`, `[system name]`), open-ended enumeration (`etc.`, `and so on`, `among others`), or open-ended escape clauses (*if necessary*, *when required*, *under suitable conditions*, *as appropriate*, *where possible*). Unlike `Vague` (which names a scalar attribute without a number), `Incomplete` leaves *what happens*, *when it triggers*, *who does it*, or *which cases are in scope* unspecified.

**Examples (5):**
1. *"The product shall give users feedback when necessary."*
   - **Why `Incomplete`:** `"when necessary"` omits the exact system states or user actions that trigger feedback, as well as the feedback format.
2. *"Transitions which occur while the train is stationary shall be initiated automatically or manually as appropriate."*
   - **Why `Incomplete`:** `"as appropriate"` leaves the decision rule between automatic and manual mode undefined.
3. *"The system shall display the xxx tab as the default tab."*
   - **Why `Incomplete`:** Contains an unresolved placeholder (`xxx`) in place of an actual specification value.
4. *"Systems supporting outbreak management must capture conveyance details, including type of conveyance, route taken, etc."*
   - **Why `Incomplete`:** Open-ended `"etc."` leaves the required data schema unbounded and untestable.
5. *"Offline mobile edits will be reconciled upon reconnection."*
   - **Why `Incomplete`:** Omits the conflict-resolution policy (last-write-wins, manual merge, field-level precedence), scope of offline entities, and failure handling.

---

## Borderline Cases & Tie-Breaking Rules

Real requirements frequently exhibit overlapping flaws (for example, both a subjective adjective and an open-ended clause, or a vague goal followed by a concrete test). Follow these deterministic precedence rules:

### Rule 1: Compound Statements with Explicit Acceptance Criteria (`Clear` vs. `Vague`/`Subjective`)
- Many real requirements (especially in PROMISE NFR) pair a high-level goal sentence with a concrete acceptance criterion in the same requirement entry (e.g., *"The response shall be fast enough to avoid interrupting the user's flow of thought. 90% of tasks shall complete within 5 seconds."*).
- **Decision:** If the second clause provides a **quantified, testable pass/fail criterion** that directly operationalizes the first clause, label the requirement **`Clear`** (because a QA team can objectively verify it). The rule engine separately flags the introductory phrase (`fast`) as a stylistic advisory.
- **Exception:** If the second clause only introduces *another* vague/subjective metric (e.g., *"95% of users shall find it easy to use"* without task/time definitions, or *"bright and vibrant colors"*), keep the ambiguity label (`Subjective` or `Vague`).

### Rule 2: Multi-Issue Precedence (`Incomplete` vs. `Subjective` vs. `Vague`)
When a single statement contains multiple genuine ambiguities without a clarifying acceptance test, label by the **dominant** defect in this order:
1. **`Incomplete` dominates `Vague` / `Subjective`** when structural placeholders, missing triggers, undefined fallback rules, or open-ended conditions (`TBD`, `etc.`, `as appropriate`, `when required`, `under suitable conditions`, missing exception behavior) block engineering design altogether—you cannot even identify the scope or inputs to measure.
   - *Example:* *"The system shall generate appropriate status alerts quickly when necessary."* -> Dominant class: **`Incomplete`** (undefined trigger `"when necessary"` and undefined `"appropriate"` alert types; rule engine also flags `"quickly"` as secondary `Vague`).
2. **`Subjective` dominates `Vague`** when the core quality relies on human opinion or aesthetics rather than an unquantified physical metric.
   - *Example:* *"The dashboard shall load quickly and feature a clean, modern, attractive layout."* -> Wait: if both are equally central, check which represents the main predicate; if the predicate centers on UI aesthetics/usability perception (*"feature a clean, modern, attractive layout"*), label **`Subjective`** (rule engine also flags `"quickly"` as `Vague`).
3. **`Vague` dominates `Incomplete`** when actor, action, and trigger condition are complete, and the *only* gap is an unquantified numeric parameter on a physical/computational metric (*"within an acceptable time"*, *"large number of concurrent requests"*, *"minimal memory footprint"*).
   - *Note on "missing threshold":* Distinguish **unquantified scalar adjectives/adverbs** (`fast`, `high throughput`, `low latency`, `multiple users` -> **`Vague`**) from **missing structural rule/boundary/policy/placeholder** (`"exceeds a pre-defined amount"`, `"for an organization-specific grace period"`, `"if necessary"`, `"prior to permanent purging"` without any retention rule -> **`Incomplete`**).

### Rule 3: Domain Standards vs. Unspecified References
- Naming a concrete, externally published standard (`ISO 9001`, `ISO 9241-171`, `AES-256-GCM`, `RFC 4180`, `WCAG 2.1 AA`, `Regulation E`) counts as **`Clear`**.
- Referencing vague, unnamed, or non-existent documents (`"appropriate guidelines"`, `"various parameters"`, `"established time frames"` when not defined, `"certain point of time"`) counts as **`Incomplete`**.

### Rule 4: Standard Role Names vs. Undefined Authorization Scope
- Concrete named roles (`"System Administrator"`, `"Nursing Staff Member"`, `"Registered Patient"`) paired with deterministic permissions are **`Clear`**.
- Unbounded references like `"appropriate access level"` or `"authorized users"` when paired with undefined conditions (`"under suitable circumstances"`) lean **`Incomplete`**; avoid borderline bare `"authorized users"` sentences in training unless paired with an explicit structural gap.
