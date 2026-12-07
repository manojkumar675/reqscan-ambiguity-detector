"""Build the curated dataset (public + synthetic) and separate handwritten test set.

Reads raw public datasets (PROMISE NFR and PURE XML) from ``data/raw/``,
verifies verbatim extraction for curated public entries, merges them with
diverse domain-authored synthetic requirements, builds the separate handwritten
test set, and enforces exact and near-duplicate leakage controls.
"""

from __future__ import annotations

import re
import sys
import zipfile
import xml.etree.ElementTree as ET
from pathlib import Path

import pandas as pd
from rapidfuzz import fuzz

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import config


# ---------------------------------------------------------------------------
# 1. Curated Public Requirements (verified verbatim from PROMISE & PURE)
#    Format: (dataset_type, identifier, label, domain, pattern_group)
#    - dataset_type="promise": identifier is row index in PROMISE-relabeled-NICE.csv
#    - dataset_type="pure": identifier is (xml_filename, exact_substring_match)
# ---------------------------------------------------------------------------
CURATED_PUBLIC: list[tuple[str, object, str, str, str]] = [
    # ==================== CLEAR (35 public) ====================
    ("promise", 0, "Clear", "enterprise_it", "pub_promise_p1_refresh"),
    ("promise", 37, "Clear", "real_estate", "pub_promise_p2_latency"),
    ("promise", 39, "Clear", "real_estate", "pub_promise_p2_latency"),
    ("promise", 41, "Clear", "real_estate", "pub_promise_p2_sync"),
    ("promise", 43, "Clear", "real_estate", "pub_promise_p2_avail"),
    ("promise", 49, "Clear", "real_estate", "pub_promise_p2_concur"),
    ("promise", 71, "Clear", "healthcare", "pub_promise_p3_mistake"),
    ("promise", 77, "Clear", "education", "pub_promise_p3_latency"),
    ("promise", 79, "Clear", "education", "pub_promise_p3_uptime"),
    ("promise", 81, "Clear", "education", "pub_promise_p3_concur"),
    ("promise", 119, "Clear", "education", "pub_promise_p3_conflict"),
    ("promise", 127, "Clear", "education", "pub_promise_p3_cancel"),
    ("promise", 153, "Clear", "banking", "pub_promise_p4_nav"),
    ("promise", 154, "Clear", "banking", "pub_promise_p4_concur"),
    ("promise", 167, "Clear", "banking", "pub_promise_p4_revoke"),
    ("promise", 187, "Clear", "banking", "pub_promise_p4_receipt"),
    ("promise", 191, "Clear", "banking", "pub_promise_p4_dup"),
    ("promise", 201, "Clear", "banking", "pub_promise_p4_purge"),
    ("promise", 215, "Clear", "automotive", "pub_promise_p5_search"),
    ("promise", 220, "Clear", "automotive", "pub_promise_p5_uptime"),
    ("promise", 243, "Clear", "automotive", "pub_promise_p5_radius"),
    ("promise", 271, "Clear", "automotive", "pub_promise_p5_scale"),
    ("promise", 291, "Clear", "enterprise_it", "pub_promise_p6_compound"),
    ("promise", 292, "Clear", "enterprise_it", "pub_promise_p6_uptime"),
    ("promise", 349, "Clear", "enterprise_it", "pub_promise_p7_recreate"),
    ("promise", 372, "Clear", "e-commerce", "pub_promise_p8_activate"),
    ("promise", 387, "Clear", "e-commerce", "pub_promise_p8_clicks"),
    ("promise", 465, "Clear", "education", "pub_promise_p9_lead"),
    ("promise", 507, "Clear", "gaming", "pub_promise_p10_inactive"),
    ("promise", 543, "Clear", "telecom", "pub_promise_p11_conn"),
    ("promise", 560, "Clear", "enterprise_it", "pub_promise_p12_msg"),
    ("promise", 598, "Clear", "gaming", "pub_promise_p14_board"),
    ("promise", 604, "Clear", "gaming", "pub_promise_p14_downtime"),
    (
        "pure",
        ("1998 - themas.xml", "The THEMAS system shall ensure the temperature reported by a given thermostat shall not exceed a maximum deviation value of 3 degrees Fahrenheit."),
        "Clear",
        "iot",
        "pub_pure_themas_temp",
    ),
    (
        "pure",
        ("2007-ertms.xml", "The train running number shall consist of a maximum of 8 numeric digits."),
        "Clear",
        "iot",
        "pub_pure_ertms_digits",
    ),

    # ==================== VAGUE (35 public) ====================
    ("promise", 7, "Vague", "enterprise_it", "pub_promise_p1_fast"),
    ("promise", 36, "Vague", "real_estate", "pub_promise_p2_accept"),
    ("promise", 40, "Vague", "real_estate", "pub_promise_p2_accept"),
    ("promise", 48, "Vague", "real_estate", "pub_promise_p2_multi"),
    ("promise", 76, "Vague", "healthcare", "pub_promise_p3_timely"),
    ("promise", 97, "Vague", "healthcare", "pub_promise_p3_integrity"),
    ("promise", 99, "Vague", "healthcare", "pub_promise_p3_secure"),
    ("promise", 179, "Vague", "banking", "pub_promise_p4_realtime"),
    ("promise", 235, "Vague", "automotive", "pub_promise_p5_dos"),
    ("promise", 344, "Vague", "enterprise_it", "pub_promise_p6_multi"),
    ("promise", 496, "Vague", "gaming", "pub_promise_p10_large"),
    ("promise", 567, "Vague", "enterprise_it", "pub_promise_p12_platform"),
    ("promise", 571, "Vague", "enterprise_it", "pub_promise_p12_platform"),
    (
        "pure",
        ("0000 - cctns.xml", "The System must be able to display several entities (cases, suspects) simultaneously."),
        "Vague",
        "enterprise_it",
        "pub_pure_cctns_several",
    ),
    (
        "pure",
        ("0000 - cctns.xml", "Frequently-executed System transactions must be designed so that they can be completed with a small number of interactions (e.g. mouse clicks)."),
        "Vague",
        "enterprise_it",
        "pub_pure_cctns_small",
    ),
    (
        "pure",
        ("0000 - cctns.xml", "The System must provide adequate response times for commonly performed functions under both standard and peak conditions"),
        "Vague",
        "enterprise_it",
        "pub_pure_cctns_adequate",
    ),
    (
        "pure",
        ("0000 - cctns.xml", "The system should be designed for access through browser-based systems and must impose minimal requirements on the client device"),
        "Vague",
        "enterprise_it",
        "pub_pure_cctns_minimal",
    ),
    (
        "pure",
        ("0000 - cctns.xml", "The system must support multiple types of communication services for remote access"),
        "Vague",
        "enterprise_it",
        "pub_pure_cctns_multi",
    ),
    (
        "pure",
        ("0000 - cctns.xml", "The system should run on multiple browsers"),
        "Vague",
        "enterprise_it",
        "pub_pure_cctns_multi",
    ),
    (
        "pure",
        ("0000 - cctns.xml", "Text quality: The quality of textual content with respect to spelling and grammar should be sufficient so as not to impede readability."),
        "Vague",
        "enterprise_it",
        "pub_pure_cctns_sufficient",
    ),
    (
        "pure",
        ("0000 - cctns.xml", "Supporting text skimming: Fast skimming of text should be supported by the provision of clear links, bulleted lists, highlighted keywords, logical headings, and short phrases and sentences."),
        "Vague",
        "enterprise_it",
        "pub_pure_cctns_fast",
    ),
    (
        "pure",
        ("1998 - themas.xml", "The THEMAS system shall only respond to temperatures that are within a reasonable value."),
        "Vague",
        "iot",
        "pub_pure_themas_reasonable",
    ),
    (
        "pure",
        ("1999 - tcs.xml", "The TCS shall have the functionality to determine the location of items of interest within the payload field of view, and express these locations in coordinates acceptable for military applications. [SSS207]"),
        "Vague",
        "iot",
        "pub_pure_tcs_acceptable",
    ),
    (
        "pure",
        ("1999 - tcs.xml", "The TCS shall have sufficient throughput to support the processing requirements of the selected data link. [SSS382]"),
        "Vague",
        "iot",
        "pub_pure_tcs_sufficient",
    ),
    (
        "pure",
        ("2005 - phin.xml", "Systems supporting OM should support multiple deployment options (e.g., client server, disconnected, and potentially web based)."),
        "Vague",
        "healthcare",
        "pub_pure_phin_multi",
    ),
    (
        "pure",
        ("2005 - phin.xml", "Systems supporting OM should allow for analytical searches based upon multiple criteria."),
        "Vague",
        "healthcare",
        "pub_pure_phin_multi",
    ),
    (
        "pure",
        ("2005 - phin.xml", "Case investigation should be supported by reusable questionnaire libraries that use common terminology (where available) to maximize the efficiency of data exchange."),
        "Vague",
        "healthcare",
        "pub_pure_phin_efficiency",
    ),
    (
        "pure",
        ("2005 - phin.xml", "Data should be accessible for use with commonly available analytical tools (e.g., SAS, SPSS, EPI-INFO, MS Access, MS Excel, Crystal Reports)."),
        "Vague",
        "healthcare",
        "pub_pure_phin_commonly",
    ),
    (
        "pure",
        ("0000 - gamma j.xml", "The system will do periodic backups through a live internet connection."),
        "Vague",
        "e-commerce",
        "pub_pure_gamma_periodic",
    ),
    (
        "pure",
        ("2008 - peering.xml", "Primary CDN has already acquired sufficient external resources."),
        "Vague",
        "enterprise_it",
        "pub_pure_peering_sufficient",
    ),
    (
        "pure",
        ("2010-blitdraft.xml", "The system shall provide searching ability to the users to quickly find specific topic material through the online help tool."),
        "Vague",
        "enterprise_it",
        "pub_pure_blit_quickly",
    ),
    (
        "pure",
        ("2007-eirene_fun_7-2.xml", "4.3.9 The batteries to be used in the mobile equipment shall have sufficient capacity to support typical railway use. (M) Electromagnetic Compatibility"),
        "Vague",
        "iot",
        "pub_pure_eirene_sufficient",
    ),
    (
        "pure",
        ("2007-eirene_fun_7-2.xml", "5.2.3.44 It shall be possible to initiate tests of the radio to provide the driver with a reasonable level of certainty that the radio and MMI are working. (M)"),
        "Vague",
        "iot",
        "pub_pure_eirene_reasonable",
    ),
    (
        "pure",
        ("2007-eirene_fun_7-2.xml", "12.3.1 The maximum length of a message segment shall be 96 characters. A message can include several segments. (M)"),
        "Vague",
        "iot",
        "pub_pure_eirene_several",
    ),
    (
        "pure",
        ("2007-ertms.xml", "It shall be possible to use multiple traction units without isolating the ETCS trainborne equipment on traction unit(s) with an in-operative cab."),
        "Vague",
        "iot",
        "pub_pure_ertms_multi",
    ),

    # ==================== SUBJECTIVE (35 public) ====================
    ("promise", 30, "Subjective", "real_estate", "pub_promise_p2_prof"),
    ("promise", 33, "Subjective", "real_estate", "pub_promise_p2_intuit"),
    ("promise", 34, "Subjective", "real_estate", "pub_promise_p2_easy"),
    ("promise", 35, "Subjective", "real_estate", "pub_promise_natural"),
    ("promise", 68, "Subjective", "healthcare", "pub_promise_p3_easy"),
    (
        "pure",
        ("2006 - eirene sys 15.xml", "If automatic network selection is implemented, the driver shall be capable of deactivating and/or re-activating this function using simple MMI actions. (M)"),
        "Subjective",
        "iot",
        "pub_pure_eirene_simple_act",
    ),
    ("promise", 74, "Subjective", "healthcare", "pub_promise_natural"),
    ("promise", 149, "Subjective", "banking", "pub_promise_p4_easy"),
    ("promise", 209, "Subjective", "automotive", "pub_promise_p5_prof"),
    ("promise", 210, "Subjective", "automotive", "pub_promise_p5_easy"),
    ("promise", 281, "Subjective", "enterprise_it", "pub_promise_p6_prof"),
    ("promise", 288, "Subjective", "enterprise_it", "pub_promise_p6_familiar"),
    ("promise", 289, "Subjective", "enterprise_it", "pub_promise_p6_intuit"),
    ("promise", 347, "Subjective", "enterprise_it", "pub_promise_p6_intuit_ui"),
    ("promise", 369, "Subjective", "enterprise_it", "pub_promise_p7_intuit"),
    ("promise", 383, "Subjective", "e-commerce", "pub_promise_p8_attract"),
    ("promise", 385, "Subjective", "e-commerce", "pub_promise_p8_modern"),
    ("promise", 389, "Subjective", "e-commerce", "pub_promise_p8_comfort"),
    ("promise", 393, "Subjective", "e-commerce", "pub_promise_p8_natural"),
    ("promise", 439, "Subjective", "e-commerce", "pub_promise_p8_offens"),
    ("promise", 440, "Subjective", "e-commerce", "pub_promise_p8_appeal"),
    ("promise", 551, "Subjective", "telecom", "pub_promise_p11_survey"),
    ("promise", 552, "Subjective", "telecom", "pub_promise_p11_survey"),
    ("promise", 555, "Subjective", "enterprise_it", "pub_promise_p12_easy"),
    (
        "pure",
        ("0000 - cctns.xml", "The System must provide End User and Administrator functions which are easy to use and intuitive throughout."),
        "Subjective",
        "enterprise_it",
        "pub_pure_cctns_easy_intuit",
    ),
    (
        "pure",
        ("0000 - cctns.xml", "The user interfaces should be designed to make them user-intuitive."),
        "Subjective",
        "enterprise_it",
        "pub_pure_cctns_user_intuit",
    ),
    (
        "pure",
        ("0000 - gamma j.xml", "The system shall employ easy to locate buttons"),
        "Subjective",
        "e-commerce",
        "pub_pure_gamma_easy_btn",
    ),
    (
        "pure",
        ("0000 - gamma j.xml", "The system shall prompt customer with friend easy to read error messages."),
        "Subjective",
        "e-commerce",
        "pub_pure_gamma_easy_err",
    ),
    (
        "pure",
        ("0000 - gamma j.xml", "The system shall be easily updatable for fixes and patches."),
        "Subjective",
        "e-commerce",
        "pub_pure_gamma_easy_upd",
    ),
    (
        "pure",
        ("0000 - gamma j.xml", "The system shall be easy to upgrade."),
        "Subjective",
        "e-commerce",
        "pub_pure_gamma_easy_upg",
    ),
    (
        "pure",
        ("0000 - gamma j.xml", "The system shall be easy to migrate or backed up via another usb drive."),
        "Subjective",
        "e-commerce",
        "pub_pure_gamma_easy_mig",
    ),
    (
        "pure",
        ("2007-eirene_fun_7-2.xml", "5.2.3.43 The actions required from the driver will be as simple as possible. (I) Invoke tests"),
        "Subjective",
        "iot",
        "pub_pure_eirene_simple",
    ),
    (
        "pure",
        ("2007-eirene_fun_7-2.xml", "6.3.2 The General purpose radio should be small, compact and easy to carry. (I)"),
        "Subjective",
        "iot",
        "pub_pure_eirene_carry",
    ),
    (
        "pure",
        ("2008 - keepass.xml", "System features are organized by use cases and functional hierarchy so that the main functions of the system will be understandable."),
        "Subjective",
        "enterprise_it",
        "pub_pure_keepass_underst",
    ),
    (
        "pure",
        ("2008 - keepass.xml", "This feature is used to keep data organized in categories for easier access."),
        "Subjective",
        "enterprise_it",
        "pub_pure_keepass_easier",
    ),

    # ==================== INCOMPLETE (35 public) ====================
    ("promise", 20, "Incomplete", "enterprise_it", "pub_promise_p1_mod"),
    ("promise", 161, "Incomplete", "banking", "pub_promise_p4_approp_lvl"),
    ("promise", 205, "Incomplete", "automotive", "pub_promise_p5_existing_hw"),
    ("promise", 226, "Incomplete", "automotive", "pub_promise_p5_maint"),
    ("promise", 228, "Incomplete", "automotive", "pub_promise_p5_launch"),
    ("promise", 300, "Incomplete", "enterprise_it", "pub_promise_p6_various_mail"),
    ("promise", 358, "Incomplete", "enterprise_it", "pub_promise_p7_certain_time"),
    ("promise", 403, "Incomplete", "e-commerce", "pub_promise_p8_failover"),
    ("promise", 404, "Incomplete", "e-commerce", "pub_promise_p8_failover"),
    ("promise", 442, "Incomplete", "e-commerce", "pub_promise_p8_approp_org"),
    ("promise", 459, "Incomplete", "e-commerce", "pub_promise_p8_various_param"),
    ("promise", 474, "Incomplete", "education", "pub_promise_p9_high_range"),
    ("promise", 477, "Incomplete", "education", "pub_promise_p9_high_avg"),
    ("promise", 584, "Incomplete", "enterprise_it", "pub_promise_p13_approp_nom"),
    ("promise", 586, "Incomplete", "enterprise_it", "pub_promise_p13_other_db"),
    (
        "pure",
        ("0000 - cctns.xml", "The System must maintain the audit trail for as long as required, which will be at least for the life of the case to which it refers."),
        "Incomplete",
        "enterprise_it",
        "pub_pure_cctns_as_long",
    ),
    (
        "pure",
        ("0000 - cctns.xml", "The System should be able to provide reports for actions on cases organised by workstation and (where technically appropriate) by network address."),
        "Incomplete",
        "enterprise_it",
        "pub_pure_cctns_where_approp",
    ),
    (
        "pure",
        ("1995 - gemini.xml", "A supportability plan will be part of the Gemini Control System. The goals and issues to be addressed by this plan and the elements of the plan are detailed below. The plan is TBD."),
        "Incomplete",
        "iot",
        "pub_pure_gemini_tbd_plan",
    ),
    (
        "pure",
        ("1995 - gemini.xml", "The internal (within the IOC) implementation of this database is to be based on EPICS. The implementation within the host workstation is TBD."),
        "Incomplete",
        "iot",
        "pub_pure_gemini_tbd_db",
    ),
    (
        "pure",
        ("1998 - themas.xml", "For each event that is generated, the THEMAS system shall identify each event and generate the appropriate event data."),
        "Incomplete",
        "iot",
        "pub_pure_themas_approp_evt",
    ),
    (
        "pure",
        ("1999 - tcs.xml", "The TCS shall have the functionality to develop an estimate of the error in computed target coordinates, and associate the error estimate with the appropriate target. [SSS208]"),
        "Incomplete",
        "iot",
        "pub_pure_tcs_approp_tgt",
    ),
    (
        "pure",
        ("1999 - tcs.xml", "TCS shall be capable of executing AV maintenance software and displaying appropriate status results. [SSS245]"),
        "Incomplete",
        "iot",
        "pub_pure_tcs_approp_stat",
    ),
    (
        "pure",
        ("2005 - phin.xml", "Systems supporting OM must have the capability to capture data about any conveyance involved in an OM investigation, including: type of conveyance, route taken (e.g., flight number), etc."),
        "Incomplete",
        "healthcare",
        "pub_pure_phin_etc_conv",
    ),
    (
        "pure",
        ("2005 - phin.xml", "Systems supporting OM should support multiple file formats for import and export, such as databases, spreadsheets, messages, and text files, among others"),
        "Incomplete",
        "healthcare",
        "pub_pure_phin_among_others",
    ),
    (
        "pure",
        ("2006 - eirene sys 15.xml", "Call setup times as defined in the EIRENE FRS shall be achieved with authentication and ciphering procedures enabled. (M) Note: Authentication may be delayed if necessary to achieve the required call setup times."),
        "Incomplete",
        "iot",
        "pub_pure_eirene_if_nec",
    ),
    (
        "pure",
        ("2006 - eirene sys 15.xml", "Each railway should define a suitable time-out interval to be applied as part of the deregistration procedure for on-train functional numbers. (O)"),
        "Incomplete",
        "iot",
        "pub_pure_eirene_timeout",
    ),
    (
        "pure",
        ("2007-eirene_fun_7-2.xml", "5.2.2.35 If any part of the call fails, an audible and visual indication shall be provided in the appropriate cab. (M)"),
        "Incomplete",
        "iot",
        "pub_pure_eirene_approp_cab",
    ),
    (
        "pure",
        ("2007-eirene_fun_7-2.xml", "7.4.3.1 Four buttons should be provided for designated stored numbers. (This facility is required for calls to local controllers, etc.) (O)"),
        "Incomplete",
        "iot",
        "pub_pure_eirene_etc_btn",
    ),
    (
        "pure",
        ("2007-ertms.xml", "Transitions which occur while the train is stationary, shall be initiated automatically or manually as appropriate."),
        "Incomplete",
        "iot",
        "pub_pure_ertms_as_approp",
    ),
    (
        "pure",
        ("2007-ertms.xml", "In case the transition has to be acknowledged and the driver fails to acknowledge as required, the ETCS shall initiate a brake application"),
        "Incomplete",
        "iot",
        "pub_pure_ertms_as_req",
    ),
    (
        "pure",
        ("2010-blitdraft.xml", "The system shall display the xxx tab as the default tab."),
        "Incomplete",
        "enterprise_it",
        "pub_pure_blit_xxx_tab",
    ),
    (
        "pure",
        ("2010-blitdraft.xml", "The system shall direct the user to the xxx Page if the user chooses to click the close button without entering any data."),
        "Incomplete",
        "enterprise_it",
        "pub_pure_blit_xxx_page",
    ),
    (
        "pure",
        ("2010-blitdraft.xml", "The Project Team must perform applicable and appropriate testing against new functionality prior to releasing that functionality/build to the production environment."),
        "Incomplete",
        "enterprise_it",
        "pub_pure_blit_approp_test",
    ),
    (
        "pure",
        ("2010-blitdraft.xml", "The Development Team shall utilize established open source frameworks instead of proprietary custom components wherever appropriate."),
        "Incomplete",
        "enterprise_it",
        "pub_pure_blit_wherever",
    ),
    (
        "pure",
        ("2010-blitdraft.xml", "The system shall display an error message if the new user is found in the [system name] system."),
        "Incomplete",
        "enterprise_it",
        "pub_pure_blit_sysname",
    ),
]


# ---------------------------------------------------------------------------
# 2. Synthetic Requirements (165 per class = 660 total; 33 per domain x 5 domains)
#    Varied sentence structures: active, passive, conditional, user stories,
#    event-driven, negative constraints, SLA/compliance rules, hardware specs.
#    Grouped by `pattern_group` so related phrasing structures never straddle
#    train and held-out test splits.
#    Format: (text, label, domain, pattern_group)
# ---------------------------------------------------------------------------
SYNTHETIC_REQUIREMENTS: list[tuple[str, str, str, str]] = [
    # ==================== CLEAR: BANKING (33) ====================
    ("After receiving a wire transfer instruction over ISO 20022, the settlement engine shall verify IBAN check digits and return an ACK or NACK within 2 seconds.", "Clear", "banking", "syn_bank_clr_wire_ack"),
    ("When an ATM withdrawal exceeds the cardholder's daily limit of $1,000, the authorization switch must decline the transaction with ISO 8583 response code 61.", "Clear", "banking", "syn_bank_clr_atm_limit"),
    ("Every card-present EMV transaction shall be cryptographically signed using 2048-bit RSA keys stored inside a FIPS 140-3 Level 3 HSM.", "Clear", "banking", "syn_bank_clr_hsm_crypto"),
    ("As a fraud analyst, I need the AML rule engine to flag any single cash deposit of $10,000 or more within 500 milliseconds of ledger posting.", "Clear", "banking", "syn_bank_clr_aml_flag"),
    ("No customer account shall be permitted to transfer funds if KYC verification status is marked 'Expired' or 'Pending'.", "Clear", "banking", "syn_bank_clr_kyc_block"),
    ("Monthly checking statements must be generated as PDF/A-1b files by 06:00 UTC on the first calendar day of each month.", "Clear", "banking", "syn_bank_clr_stmt_sched"),
    ("Once three consecutive incorrect OTP codes are entered during 3-D Secure challenge, the session shall terminate and lock card-not-present payments for 30 minutes.", "Clear", "banking", "syn_bank_clr_otp_lock"),
    ("The core ledger API shall sustain 1,500 write transactions per second with a 99th-percentile commit latency under 120 milliseconds.", "Clear", "banking", "syn_bank_clr_ledger_perf"),
    ("All inter-bank ACH batch files must conform to NACHA 2024 fixed-width 94-character record formatting before transmission.", "Clear", "banking", "syn_bank_clr_nacha_fmt"),
    ("Interest accrual calculations for savings accounts shall run daily at 23:55 EST using an Actual/365 day-count convention rounded half-up to 4 decimal places.", "Clear", "banking", "syn_bank_clr_interest_calc"),
    ("If a mobile check deposit image exhibits resolution below 200 DPI, the capture SDK shall reject the frame and display error code CHK-204.", "Clear", "banking", "syn_bank_clr_chk_dpi"),
    ("Loan origination records and attached income documents shall be retained in immutable WORM storage for 7 years following loan closure.", "Clear", "banking", "syn_bank_clr_worm_ret"),
    ("Currency conversion quotes returned by the FX endpoint must include bid, ask, and mid-market rates accurate to 5 decimal places and stamped with an ISO 8601 UTC timestamp.", "Clear", "banking", "syn_bank_clr_fx_quote"),
    ("The mobile banking app shall enforce TLS 1.3 with certificate pinning on every API call to api.bankcore.internal.", "Clear", "banking", "syn_bank_clr_tls_pin"),
    ("When a SEPA Instant Credit Transfer cannot settle within 10 seconds, the clearing gateway must reverse the debit and notify the originating bank within 1 second.", "Clear", "banking", "syn_bank_clr_sepa_rev"),
    ("Account balance snapshots exported for regulatory reporting shall reconcile to zero discrepancy against general ledger totals before 07:00 UTC daily.", "Clear", "banking", "syn_bank_clr_gl_recon"),
    ("Credit card PAN values shall never appear in application debug logs; only the final 4 digits may be printed in masked form.", "Clear", "banking", "syn_bank_clr_pan_mask"),
    ("During scheduled Sunday maintenance from 02:00 to 03:00 UTC, read-only balance inquiries must remain available with 99.9% uptime.", "Clear", "banking", "syn_bank_clr_maint_ro"),
    ("The mortgage underwriting workflow shall compute debt-to-income ratio by dividing total monthly debt obligations by verified gross monthly income rounded to 2 decimal places.", "Clear", "banking", "syn_bank_clr_dti_math"),
    ("As a compliance officer, I must be able to export suspicious activity logs filtered by date range and branch ID as RFC 4180 CSV within 5 seconds for up to 50,000 rows.", "Clear", "banking", "syn_bank_clr_sar_csv"),
    ("Overdraft fee waivers initiated by branch tellers exceeding $75 require secondary supervisor approval using a hardware FIDO2 token.", "Clear", "banking", "syn_bank_clr_fee_dual"),
    ("Scheduled recurring bill payments falling on a federal holiday shall execute on the immediately preceding business day at 08:00 local bank time.", "Clear", "banking", "syn_bank_clr_bill_holiday"),
    ("Each SWIFT MT103 message ingested by the treasury router must pass XSD schema validation before entering the sanctions screening queue.", "Clear", "banking", "syn_bank_clr_swift_xsd"),
    ("Card activation via IVR requires matching the 16-digit card number, 4-digit birth year, and the registered 10-digit mobile number.", "Clear", "banking", "syn_bank_clr_ivr_act"),
    ("Treasury sweep transfers between linked sweep accounts shall execute whenever the operating balance exceeds $250,000 at 17:00 EST.", "Clear", "banking", "syn_bank_clr_treasury_sweep"),
    ("The retail banking web portal shall comply with WCAG 2.1 Level AA contrast ratios of at least 4.5:1 for all body text.", "Clear", "banking", "syn_bank_clr_wcag"),
    ("Stop-payment orders placed on uncashed checks must remain active in the clearing filter for 180 calendar days from submission.", "Clear", "banking", "syn_bank_clr_stop_chk"),
    ("Upon receiving a PSD2 OAuth2 revocation callback, the open-banking gateway shall invalidate all active refresh tokens within 5 seconds.", "Clear", "banking", "syn_bank_clr_psd2_revoke"),
    ("Real-time card alerts shall dispatch an SMS or push notification for every approved transaction over $50 within 3 seconds of authorization.", "Clear", "banking", "syn_bank_clr_tx_alert"),
    ("Failed login lockouts on corporate treasury portals must write an audit event containing user ID, source IPv4/IPv6 address, and UTC timestamp to syslog.", "Clear", "banking", "syn_bank_clr_audit_log"),
    ("Biometric unlock on iOS and Android banking clients shall fall back to the 6-digit app PIN after 3 unrecognized FaceID or fingerprint attempts.", "Clear", "banking", "syn_bank_clr_bio_fb"),
    ("Chargeback evidence packets uploaded by merchants shall accept PDF and PNG files up to 15 MB per dispute case.", "Clear", "banking", "syn_bank_clr_cb_upload"),
    ("Dormant accounts with zero customer-initiated activity for 36 consecutive months must transition to 'Dormant' status and require branch re-verification before debit.", "Clear", "banking", "syn_bank_clr_dormant"),

    # ==================== CLEAR: HEALTHCARE (33) ====================
    ("The EHR system shall exchange patient demographics and allergy lists using HL7 FHIR R4 JSON resources validated against US Core profiles.", "Clear", "healthcare", "syn_hlth_clr_fhir"),
    ("When a prescribed opioid dose exceeds 90 morphine milligram equivalents per day, the CPOE screen must display a mandatory hard-stop clinical alert.", "Clear", "healthcare", "syn_hlth_clr_opioid_alert"),
    ("Every clinician session on shared ward workstations must automatically lock after 180 seconds of keyboard and pointer inactivity.", "Clear", "healthcare", "syn_hlth_clr_idle_lock"),
    ("Lab results flagged with critical potassium values below 2.5 mmol/L or above 6.5 mmol/L shall trigger an automated pager alert to the attending physician within 60 seconds.", "Clear", "healthcare", "syn_hlth_clr_crit_lab"),
    ("Radiology PACS storage must retain uncompressed mammography studies in lossless JPEG 2000 format for at least 10 years for adult patients.", "Clear", "healthcare", "syn_hlth_clr_pacs_ret"),
    ("No outpatient appointment may be booked into a provider slot that overlaps an existing confirmed visit or blocked surgical block on the calendar.", "Clear", "healthcare", "syn_hlth_clr_sched_overlap"),
    ("As a triage nurse, I need vital-sign imports from bedside monitors to populate patient flowsheets within 5 seconds of measurement capture.", "Clear", "healthcare", "syn_hlth_clr_vitals_sync"),
    ("Patient portal password resets must enforce a minimum length of 14 characters, prohibit the last 10 passwords, and send confirmation via verified SMS or email.", "Clear", "healthcare", "syn_hlth_clr_pwd_policy"),
    ("Electronic prescriptions for Schedule II controlled substances shall require two-factor EPCS signing conforming to DEA 21 CFR Part 1311.", "Clear", "healthcare", "syn_hlth_clr_epcs"),
    ("If a patient lacks a documented weight measured within the past 30 days, pediatric weight-based dosing calculators must block submission until weight is entered.", "Clear", "healthcare", "syn_hlth_clr_peds_wt"),
    ("Medical billing exports shall map every procedure to valid CPT-4 codes and at least one ICD-10-CM diagnosis code prior to EDI 837P generation.", "Clear", "healthcare", "syn_hlth_clr_edi_coding"),
    ("Audit logs recording reads and edits of Protected Health Information must capture user role, patient MRN, action type, and UTC timestamp in append-only storage for 6 years.", "Clear", "healthcare", "syn_hlth_clr_hipaa_audit"),
    ("Barcode medication administration scanners must verify both the patient wristband MRN and medication NDC barcode before recording a dose as administered.", "Clear", "healthcare", "syn_hlth_clr_bcma"),
    ("Telehealth video consultations shall maintain adaptive H.264 streams at a minimum of 720p and 24 frames per second whenever available bandwidth exceeds 1.5 Mbps.", "Clear", "healthcare", "syn_hlth_clr_tele_video"),
    ("When a blood bank unit approaches within 48 hours of expiration, the inventory tracker shall list it under 'Expiring Soon' and send a daily 07:00 email to lab supervisors.", "Clear", "healthcare", "syn_hlth_clr_blood_exp"),
    ("Discharge summaries must be routed to the patient's primary care physician via Direct Secure Messaging within 24 hours of inpatient discharge sign-off.", "Clear", "healthcare", "syn_hlth_clr_disch_dsm"),
    ("Immunization registry submissions shall transmit VXU messages using HL7 v2.5.1 encoding within 15 minutes of vaccine administration.", "Clear", "healthcare", "syn_hlth_clr_hl7_vxu"),
    ("The clinical trial randomization module shall assign subjects using stratified permuted blocks of size 4 and log the allocation seed with SHA-256 checksums.", "Clear", "healthcare", "syn_hlth_clr_trial_rand"),
    ("Patient intake kiosks shall wipe all cached browser form memory immediately upon clicking 'Submit' or after 90 seconds of inactivity.", "Clear", "healthcare", "syn_hlth_clr_kiosk_wipe"),
    ("Allergy cross-sensitivity checks must evaluate active drug-class mappings against SNOMED CT and RxNorm tables within 300 milliseconds of order selection.", "Clear", "healthcare", "syn_hlth_clr_allergy_chk"),
    ("Surgical instrument sterilization cycles must log autoclave temperature in degrees Celsius, chamber pressure in kPa, and duration in minutes for each tray ID.", "Clear", "healthcare", "syn_hlth_clr_steril_log"),
    ("Patients requesting electronic copies of medical records through the portal shall receive downloadable CCDA XML and PDF bundles within 3 business days.", "Clear", "healthcare", "syn_hlth_clr_ccda_export"),
    ("Emergency department wait-board displays in public waiting areas must omit patient names and show only anonymized tracking codes and triage levels 1 through 5.", "Clear", "healthcare", "syn_hlth_clr_ed_privacy"),
    ("When an insulin pump telemetry packet reports battery voltage below 1.15 V, the remote monitoring server shall raise a Priority-2 care-team ticket within 2 minutes.", "Clear", "healthcare", "syn_hlth_clr_pump_batt"),
    ("Insurance eligibility checks via X12 270/271 transactions must execute automatically 48 hours before scheduled outpatient procedures.", "Clear", "healthcare", "syn_hlth_clr_x12_elig"),
    ("Specimen labels printed at phlebotomy stations shall encode the 12-digit accession number in Code 128 barcode format alongside patient full name and DOB.", "Clear", "healthcare", "syn_hlth_clr_spec_lbl"),
    ("Pathology report addenda signed after initial verification shall preserve the original version intact and increment the revision counter from v1 to v2.", "Clear", "healthcare", "syn_hlth_clr_path_ver"),
    ("Hospital bed-management dashboards must refresh room occupancy states via WebSocket push within 3 seconds of housekeeping status updates.", "Clear", "healthcare", "syn_hlth_clr_bed_ws"),
    ("Consent forms captured on signature pads shall embed signer timestamp, IP address, and a 300 DPI PNG signature image inside a locked PDF.", "Clear", "healthcare", "syn_hlth_clr_consent_pdf"),
    ("During inpatient transfer between ICU and step-down units, medication reconciliation must be co-signed by both the receiving physician and nurse before active orders resume.", "Clear", "healthcare", "syn_hlth_clr_med_rec"),
    ("Vaccine refrigerator sensors reporting temperatures outside 2 C to 8 C for 10 consecutive minutes shall activate both audible alarms and SMS alerts to pharmacy staff.", "Clear", "healthcare", "syn_hlth_clr_cold_chain"),
    ("The clinical API gateway shall throttle external third-party SMART-on-FHIR apps to 120 requests per minute per client_id.", "Clear", "healthcare", "syn_hlth_clr_rate_limit"),
    ("Genomic VCF uploads larger than 2 GB must support resumable multipart S3 uploads with per-part MD5 verification.", "Clear", "healthcare", "syn_hlth_clr_vcf_upload"),

    # ==================== CLEAR: E-COMMERCE (33) ====================
    ("Upon clicking 'Place Order', the checkout service must reserve SKU inventory in Redis with a 10-minute TTL before invoking the payment processor.", "Clear", "e-commerce", "syn_ecom_clr_inv_hold"),
    ("Promo codes marked single-use shall reject redemption once the customer's account_id has one completed order referencing that code.", "Clear", "e-commerce", "syn_ecom_clr_promo_once"),
    ("Product catalog search queries must return the first 24 matching items ranked by relevance within 250 milliseconds at p95 under 500 QPS.", "Clear", "e-commerce", "syn_ecom_clr_search_p95"),
    ("When a buyer cancels an order prior to warehouse status 'Packed', the payment module shall issue an automatic full refund to the original payment method within 15 minutes.", "Clear", "e-commerce", "syn_ecom_clr_auto_refund"),
    ("Product image uploads by marketplace sellers must be JPEG or WebP files with minimum dimensions of 800x800 pixels and maximum file size of 5 MB.", "Clear", "e-commerce", "syn_ecom_clr_img_spec"),
    ("Sales tax calculation at checkout shall query the tax engine by shipping postal code, state, and product taxability category with rounding to 2 decimal places.", "Clear", "e-commerce", "syn_ecom_clr_tax_calc"),
    ("As a shopper, I want out-of-stock variants to display a disabled 'Out of Stock' button and allow email restock subscription using a validated RFC 5322 address.", "Clear", "e-commerce", "syn_ecom_clr_oos_btn"),
    ("Shopping cart contents for unauthenticated guests must persist in browser storage for 14 days and merge with the server cart upon login.", "Clear", "e-commerce", "syn_ecom_clr_cart_merge"),
    ("No seller payout shall be released until 72 hours after carrier webhook confirmation of 'Delivered' status.", "Clear", "e-commerce", "syn_ecom_clr_payout_hold"),
    ("Order confirmation emails containing itemized SKU prices, shipping address, and tracking URL must be queued within 10 seconds of payment capture.", "Clear", "e-commerce", "syn_ecom_clr_conf_email"),
    ("Product review submissions shall permit ratings strictly from 1 to 5 stars and restrict text length between 10 and 2,000 UTF-8 characters.", "Clear", "e-commerce", "syn_ecom_clr_review_bounds"),
    ("Dynamic shipping rate calculation must fetch live carrier quotes from UPS and FedEx APIs with a 1,500 ms timeout, falling back to flat $7.99 ground rate if both time out.", "Clear", "e-commerce", "syn_ecom_clr_ship_fb"),
    ("Flash sale inventory counters must decrement atomically so overselling occurs in 0% of concurrent checkout requests.", "Clear", "e-commerce", "syn_ecom_clr_flash_atom"),
    ("Guest checkout must capture email address, shipping street, city, postal code, and phone number before enabling the 'Continue to Payment' button.", "Clear", "e-commerce", "syn_ecom_clr_guest_req"),
    ("Return merchandise authorization labels expire 30 calendar days after issuance and automatically transition unused RMA records to 'Expired'.", "Clear", "e-commerce", "syn_ecom_clr_rma_exp"),
    ("Currency display switching between USD, EUR, and GBP shall update all catalog prices using ECB daily reference rates refreshed at 16:00 CET.", "Clear", "e-commerce", "syn_ecom_clr_fx_disp"),
    ("The storefront must achieve a Lighthouse accessibility score of at least 90 and serve product thumbnails in responsive srcset sizes.", "Clear", "e-commerce", "syn_ecom_clr_a11y_score"),
    ("Gift card balances may be split across multiple orders and must deduct down to $0.00 before charging the secondary credit card for any remainder.", "Clear", "e-commerce", "syn_ecom_clr_gift_split"),
    ("Warehouse pick-lists generated for batch fulfillment shall sort items by aisle and bin location ascending and export as 4x6 inch ZPL thermal labels.", "Clear", "e-commerce", "syn_ecom_clr_zpl_pick"),
    ("If a charge fails AVS postal-code verification, the gateway must decline authorization and display message 'Billing postal code does not match card issuer records.'", "Clear", "e-commerce", "syn_ecom_clr_avs_msg"),
    ("Wishlist items shared via public URL shall expose item titles, images, and prices while concealing the owner's email and shipping street address.", "Clear", "e-commerce", "syn_ecom_clr_wish_priv"),
    ("Subscription renewal charges must retry failed cards at 24 hours, 72 hours, and 7 days before suspending membership status.", "Clear", "e-commerce", "syn_ecom_clr_sub_retry"),
    ("Seller CSV bulk catalog imports containing more than 10,000 SKUs shall process asynchronously and email a row-level error report within 5 minutes.", "Clear", "e-commerce", "syn_ecom_clr_csv_imp"),
    ("Free shipping thresholds apply strictly when order subtotal after discounts and before tax equals or exceeds $50.00.", "Clear", "e-commerce", "syn_ecom_clr_free_ship"),
    ("Price-drop alerts shall trigger once when a watchlisted SKU decreases by at least 5% compared to the price at subscription time.", "Clear", "e-commerce", "syn_ecom_clr_price_drop"),
    ("All webhook callbacks from Stripe and PayPal must pass HMAC-SHA256 signature verification before modifying order payment status.", "Clear", "e-commerce", "syn_ecom_clr_hmac_wh"),
    ("Customers requesting GDPR account erasure must have personal identifiers anonymized within 30 calendar days while retaining financial invoice totals for 7 years.", "Clear", "e-commerce", "syn_ecom_clr_gdpr_del"),
    ("B2B wholesale tier pricing shall apply a 12% discount for quantities of 50 to 199 units and a 20% discount for 200 or more units of the same SKU.", "Clear", "e-commerce", "syn_ecom_clr_tier_disc"),
    ("Live chat widget transcripts between buyers and support agents must be archived under the associated order ID for 24 months.", "Clear", "e-commerce", "syn_ecom_clr_chat_arch"),
    ("Abandoned cart reminder emails shall send once 4 hours after last cart modification only if the customer opted into marketing emails.", "Clear", "e-commerce", "syn_ecom_clr_aband_cart"),
    ("Each invoice PDF must display seller tax registration number, invoice serial number, line-item VAT rate, and net/gross totals.", "Clear", "e-commerce", "syn_ecom_clr_inv_fields"),
    ("Product autocomplete suggestions shall display up to 8 matching titles after the user types at least 2 characters.", "Clear", "e-commerce", "syn_ecom_clr_autocmp"),
    ("Marketplace fraud scoring must hold orders scoring above 85 out of 100 in 'Manual Review' queue instead of auto-capturing funds.", "Clear", "e-commerce", "syn_ecom_clr_fraud_hold"),

    # ==================== CLEAR: EDUCATION (33) ====================
    ("The LMS shall allow instructors to export student gradebooks as UTF-8 CSV or XLSX files containing student ID, section, and numeric scores within 10 seconds.", "Clear", "education", "syn_edu_clr_grade_exp"),
    ("When a student submits a programming assignment before the UTC deadline, the autograder must return unit-test pass counts and stdout feedback within 45 seconds.", "Clear", "education", "syn_edu_clr_autograder"),
    ("Late assignment submissions shall incur a 10% score deduction per 24-hour period past the due date and be rejected automatically after 72 hours.", "Clear", "education", "syn_edu_clr_late_pen"),
    ("Online timed quizzes must autosave student answers to the server every 15 seconds and submit automatically when the countdown reaches 00:00.", "Clear", "education", "syn_edu_clr_quiz_save"),
    ("As an academic advisor, I must be able to view prerequisite completion flags for every enrolled undergraduate before approving course registration.", "Clear", "education", "syn_edu_clr_prereq_chk"),
    ("No student may enroll in a lab section whose capacity limit of 30 seats has already been reached unless an administrator enters an explicit override.", "Clear", "education", "syn_edu_clr_cap_block"),
    ("Plagiarism similarity checks on PDF and DOCX essay uploads shall generate percentage overlap reports against institutional repositories within 3 minutes.", "Clear", "education", "syn_edu_clr_plag_rep"),
    ("Course lecture videos uploaded in MP4 format must be transcoded into HLS streams with 360p, 720p, and 1080p bitrates plus WebVTT closed captions.", "Clear", "education", "syn_edu_clr_hls_cap"),
    ("Attendance QR codes displayed at the start of lectures shall rotate every 20 seconds and accept check-ins only from authenticated enrolled students.", "Clear", "education", "syn_edu_clr_qr_attend"),
    ("Students granted 1.5x disability accommodation time must automatically receive 90 minutes on any 60-minute departmental exam.", "Clear", "education", "syn_edu_clr_accom_time"),
    ("Course rosters must synchronize nightly at 01:00 local campus time with the Registrar Banner database via SFTP.", "Clear", "education", "syn_edu_clr_banner_sync"),
    ("GPA calculation shall weight course grade points by credit hours and truncate or round to 2 decimal places according to the 4.0 institutional scale.", "Clear", "education", "syn_edu_clr_gpa_math"),
    ("Discussion forum posts flagged for academic integrity review must be hidden from student view within 500 milliseconds while preserving full revision history for faculty.", "Clear", "education", "syn_edu_clr_forum_mod"),
    ("Proctoring browser lockouts during online exams must disable clipboard paste, screen capture APIs, and secondary browser tabs while logging focus-loss timestamps.", "Clear", "education", "syn_edu_clr_proctor_lock"),
    ("The LMS shall support LTI 1.3 Advantage tool launches with OAuth 2.0 JWT verification against external virtual lab providers.", "Clear", "education", "syn_edu_clr_lti_auth"),
    ("Parents of K-12 students shall receive automated email digests every Friday at 17:00 listing missing assignments and current percentage grades.", "Clear", "education", "syn_edu_clr_parent_dig"),
    ("Degree audit reports must validate credit distribution across core, elective, and capstone categories against the student's matriculation catalog year.", "Clear", "education", "syn_edu_clr_deg_audit"),
    ("Waitlist promotion notifications sent via SMS and campus email expire after 24 hours, advancing the seat offer to the next waitlisted student if unclaimed.", "Clear", "education", "syn_edu_clr_waitlist"),
    ("Faculty rubric grading forms must allow integer point assignments per criterion and require a text comment whenever total score falls below 60%.", "Clear", "education", "syn_edu_clr_rubric"),
    ("Transcript PDF requests verified by alumni shall embed a digitally signed QR verification link verifiable at verify.university.edu.", "Clear", "education", "syn_edu_clr_trans_qr"),
    ("Quiz question banks randomized per student must draw 20 distinct questions from a pool of at least 60 items without repeats per attempt.", "Clear", "education", "syn_edu_clr_qbank_draw"),
    ("Students dropping a course before the 14th calendar day of the semester must be removed from the transcript without a 'W' grade notation.", "Clear", "education", "syn_edu_clr_drop_census"),
    ("Peer review assignments must match each submitted paper to exactly 3 distinct classmates using anonymized numeric aliases.", "Clear", "education", "syn_edu_clr_peer_rev"),
    ("Library reserve PDFs watermarked with downloader student ID and timestamp must restrict downloads to 10 files per student per day.", "Clear", "education", "syn_edu_clr_lib_wm"),
    ("The mobile campus app shall display real-time classroom capacity and building room coordinates synced from the Space Management REST API every 5 minutes.", "Clear", "education", "syn_edu_clr_room_api"),
    ("Scholarship eligibility batch jobs must evaluate cumulative GPA >= 3.50 and enrolled credits >= 12 on the Monday following grade finalization.", "Clear", "education", "syn_edu_clr_schol_job"),
    ("FERPA directory-opt-out flags on student profiles must exclude the student's name, email, and enrollment status from public search endpoints.", "Clear", "education", "syn_edu_clr_ferpa_opt"),
    ("Course evaluations remain strictly anonymous; responses may only be displayed to instructors once at least 5 students submit and final grades are posted.", "Clear", "education", "syn_edu_clr_eval_anon"),
    ("Interactive SCORM 1.2 and xAPI learning modules shall record completion status and percentage score back to the LMS gradebook upon module exit.", "Clear", "education", "syn_edu_clr_scorm_sync"),
    ("Exam room seating charts must ensure no two adjacent assigned seats receive the same exam version A or B.", "Clear", "education", "syn_edu_clr_seat_ver"),
    ("Faculty office-hour booking slots shall enforce 15-minute intervals and prevent double-booking across Google Calendar and LMS schedules.", "Clear", "education", "syn_edu_clr_office_hr"),
    ("Research ethics IRB submissions shall require PI electronic signature, protocol PDF, and CITI training expiration check prior to committee routing.", "Clear", "education", "syn_edu_clr_irb_gate"),
    ("Certificate issuance upon MOOC completion shall generate a unique 16-character verification hash once all graded modules reach at least 80%.", "Clear", "education", "syn_edu_clr_mooc_cert"),

    # ==================== CLEAR: IOT (33) ====================
    ("Soil moisture sensor nodes shall sample volumetric water content every 15 minutes and transmit JSON payloads over LoRaWAN SF7 at 915 MHz.", "Clear", "iot", "syn_iot_clr_soil_lora"),
    ("If a smart thermostat loses Wi-Fi connectivity for more than 60 seconds, it must continue running the locally stored 7-day setpoint schedule without rebooting.", "Clear", "iot", "syn_iot_clr_thermo_off"),
    ("OTA firmware images downloaded by edge gateways shall pass ECDSA P-256 signature verification before writing to the inactive flash partition.", "Clear", "iot", "syn_iot_clr_ota_ecdsa"),
    ("When an industrial vibration sensor detects RMS acceleration above 12.0 mm/s for 5 consecutive seconds, the PLC must trip the conveyor emergency relay within 50 milliseconds.", "Clear", "iot", "syn_iot_clr_vib_trip"),
    ("Every MQTT telemetry connection between smart meters and the ingestion broker shall authenticate using mutual TLS 1.2 with X.509 device certificates.", "Clear", "iot", "syn_iot_clr_mqtt_mtls"),
    ("Wearable pulse-oximeter bands must advertise BLE 5.0 GATT characteristics at 1 Hz and operate for at least 72 hours on a single 250 mAh charge.", "Clear", "iot", "syn_iot_clr_ble_batt"),
    ("Cold-storage warehouse gateways shall buffer up to 48 hours of 1-minute temperature readings in local SQLite storage during cellular backhaul outages.", "Clear", "iot", "syn_iot_clr_buf_sqlite"),
    ("As a fleet operator, I want GPS asset trackers to switch from 60-second reporting to 10-second intervals whenever ignition state transitions to ON.", "Clear", "iot", "syn_iot_clr_gps_ign"),
    ("Smart door locks must unlock within 400 milliseconds of receiving an authenticated Zigbee 3.0 command and relock automatically after 30 seconds if the reed sensor remains closed.", "Clear", "iot", "syn_iot_clr_lock_zigbee"),
    ("Solar inverter telemetry collectors shall poll Modbus TCP registers 40001 through 40120 every 5 seconds and discard readings with invalid CRC checksums.", "Clear", "iot", "syn_iot_clr_modbus_crc"),
    ("Acoustic glass-break detectors must sample at 16 kHz and trigger an alarm only when both a low-frequency thud (50-150 Hz) and high-frequency shatter (>4 kHz) occur within 500 ms.", "Clear", "iot", "syn_iot_clr_glass_freq"),
    ("Watchdog timers on agricultural irrigation controllers must force all solenoid valves closed if the microcontroller fails to pet the watchdog within 2 seconds.", "Clear", "iot", "syn_iot_clr_wdt_valve"),
    ("Automated street-light nodes shall dim LED output to 30% between 00:00 and 05:00 local time unless radar motion sensors detect vehicles within 40 meters.", "Clear", "iot", "syn_iot_clr_streetlight"),
    ("Time-series ingestion pipelines must process 100,000 sensor events per second while retaining raw 1-second metrics for 30 days and 5-minute rollups for 5 years.", "Clear", "iot", "syn_iot_clr_ts_ingest"),
    ("EV fast-charger controllers shall communicate session telemetry using OCPP 2.0.1 over WebSockets and halt current flow within 100 ms upon ground-fault detection.", "Clear", "iot", "syn_iot_clr_ocpp_gfci"),
    ("Smoke and CO detectors compliant with UL 217 must emit an 85 dBA Temporal-3 horn pattern whenever CO concentration exceeds 70 ppm for 60 minutes.", "Clear", "iot", "syn_iot_clr_co_ul217"),
    ("Drone geofencing firmware shall prevent takeoff and trigger hover-in-place if GPS coordinates fall within 500 meters of restricted airport polygons.", "Clear", "iot", "syn_iot_clr_drone_geo"),
    ("Smart water meters must transmit cumulative flow in liters accurate to +/-1.5% across flow rates from 15 L/h to 2,500 L/h.", "Clear", "iot", "syn_iot_clr_water_acc"),
    ("During OTA rollback, if a newly booted image fails three consecutive health-check pings within 90 seconds, the bootloader must revert to the previous verified bank.", "Clear", "iot", "syn_iot_clr_ota_rb"),
    ("Home automation hubs shall execute Matter 1.2 local scene triggers entirely over LAN with end-to-end latency under 100 milliseconds when WAN is offline.", "Clear", "iot", "syn_iot_clr_matter_lan"),
    ("Tire-pressure monitoring sensors on commercial trucks shall transmit pressure in kPa (+/-3 kPa accuracy) and internal temperature every 30 seconds while moving.", "Clear", "iot", "syn_iot_clr_tpms"),
    ("Industrial CNC gateways must reject unsigned configuration payloads and log rejected commands with timestamp and source MAC address.", "Clear", "iot", "syn_iot_clr_cnc_sec"),
    ("Air quality monitors measuring PM2.5 via laser scattering shall perform a 60-second zero-point purge every 24 hours at 03:00 local time.", "Clear", "iot", "syn_iot_clr_pm25_purge"),
    ("Smart parking ultrasonic sensors shall publish 'Occupied' status only after detecting a vehicle within 1.8 meters for 4 continuous seconds.", "Clear", "iot", "syn_iot_clr_park_deb"),
    ("Battery-powered NB-IoT flood sensors must remain in deep sleep drawing under 5 microamps between 6-hour scheduled heartbeats unless water contact closes the interrupt pin.", "Clear", "iot", "syn_iot_clr_nbiot_sleep"),
    ("Substation relays shall synchronize internal clocks to UTC within +/-1 millisecond using IEEE 1588 PTPv2.", "Clear", "iot", "syn_iot_clr_ptp_sync"),
    ("Automated greenhouse misting nozzles shall activate for 12 seconds whenever relative humidity drops below 65% and ambient light exceeds 15,000 lux.", "Clear", "iot", "syn_iot_clr_greenhouse"),
    ("Medical fridge RFID inventory cabinets must scan passive UHF tags within 2 seconds of door closure and upload delta item counts via HTTPS.", "Clear", "iot", "syn_iot_clr_rfid_cab"),
    ("Connected dashcams shall overwrite oldest non-event video segments once microSD usage exceeds 85% while locking +/-30 second clips triggered by >2.5g impact.", "Clear", "iot", "syn_iot_clr_dash_loop"),
    ("Factory robotic arms must disable pneumatic grippers immediately whenever safety light-curtain beam interruption persists longer than 10 milliseconds.", "Clear", "iot", "syn_iot_clr_robot_curt"),
    ("Smart elevator predictive maintenance agents shall sample motor current at 2 kHz during each ascent and upload FFT spectral summaries after landing.", "Clear", "iot", "syn_iot_clr_elev_fft"),
    ("Building HVAC controllers using BACnet/IP must clamp supply-air static pressure between 0.5 and 2.5 inches w.c. during occupied hours 07:00-19:00.", "Clear", "iot", "syn_iot_clr_bacnet_clamp"),
    ("Telemetry compression on satellite buoys shall pack sensor structs into CBOR binary payloads no larger than 50 bytes per transmission.", "Clear", "iot", "syn_iot_clr_buoy_cbor"),

    # ==================== VAGUE: BANKING (33) ====================
    ("The mobile banking dashboard shall load account balances quickly after biometric login.", "Vague", "banking", "syn_bank_vag_quick_load"),
    ("Fraud scoring models must evaluate incoming card transactions efficiently to avoid delaying checkout.", "Vague", "banking", "syn_bank_vag_eff_fraud"),
    ("The payment gateway should handle high transaction volume during holiday shopping spikes without noticeable slowdowns.", "Vague", "banking", "syn_bank_vag_high_vol"),
    ("Wire transfer confirmations must be delivered to corporate treasurers in a timely manner.", "Vague", "banking", "syn_bank_vag_timely_wire"),
    ("The core banking ledger shall support multiple currencies and large numbers of concurrent branch tellers.", "Vague", "banking", "syn_bank_vag_multi_curr"),
    ("Credit underwriting batch jobs ought to process loan applications rapidly overnight.", "Vague", "banking", "syn_bank_vag_rapid_batch"),
    ("As a portfolio manager, I expect the trading terminal to stream market ticks with minimal delay.", "Vague", "banking", "syn_bank_vag_min_delay"),
    ("Statement PDF downloads must finish within an acceptable time even for accounts with long histories.", "Vague", "banking", "syn_bank_vag_accept_time"),
    ("The ATM network controller shall maintain high availability across all regional branches.", "Vague", "banking", "syn_bank_vag_high_avail"),
    ("AML screening rules should minimize false positives while preserving adequate detection accuracy.", "Vague", "banking", "syn_bank_vag_adeq_acc"),
    ("Inter-service RPC calls inside the clearing platform must consume minimal CPU and memory overhead.", "Vague", "banking", "syn_bank_vag_min_cpu"),
    ("Customers initiating peer-to-peer transfers should see updated balances almost immediately.", "Vague", "banking", "syn_bank_vag_almost_imm"),
    ("The treasury risk engine shall recalculate value-at-risk metrics frequently throughout the trading session.", "Vague", "banking", "syn_bank_vag_freq_var"),
    ("Audit database replicas must retain sufficient historical records for regulatory inspections.", "Vague", "banking", "syn_bank_vag_suff_hist"),
    ("Credit score inquiries sent to external bureaus need to complete fast enough not to frustrate applicants.", "Vague", "banking", "syn_bank_vag_fast_enq"),
    ("Check imaging scanners at teller windows should capture crisp images with reasonable file sizes.", "Vague", "banking", "syn_bank_vag_reas_size"),
    ("The open-banking OAuth server must scale smoothly when several fintech partners query balances simultaneously.", "Vague", "banking", "syn_bank_vag_sev_part"),
    ("Failed settlement retries should back off gradually before alerting operations teams.", "Vague", "banking", "syn_bank_vag_grad_retry"),
    ("Password hashing on the wealth portal shall enforce strong computational work factors against brute-force guessing.", "Vague", "banking", "syn_bank_vag_strong_hash"),
    ("Mobile check deposit uploads ought to use bandwidth economically over cellular connections.", "Vague", "banking", "syn_bank_vag_econ_bw"),
    ("Database failover between primary and standby banking regions must complete shortly after a node outage.", "Vague", "banking", "syn_bank_vag_shortly_fo"),
    ("The card tokenization service shall store encryption keys securely with high resilience against tampering.", "Vague", "banking", "syn_bank_vag_high_resil"),
    ("Merchant settlement payouts should batch cleanly so reconciliation finishes early each morning.", "Vague", "banking", "syn_bank_vag_early_recon"),
    ("Interest rate simulations for portfolio stress tests must run promptly upon analyst request.", "Vague", "banking", "syn_bank_vag_prompt_sim"),
    ("Branch queueing kiosks shall support many simultaneous check-ins during busy lunch periods.", "Vague", "banking", "syn_bank_vag_many_chk"),
    ("The compliance archival service needs to compress call-center recordings tightly to save storage costs.", "Vague", "banking", "syn_bank_vag_tight_comp"),
    ("Foreign exchange spread feeds shall synchronize regularly with liquidity providers.", "Vague", "banking", "syn_bank_vag_reg_sync"),
    ("Loan amortization APIs must keep response payloads compact and return results briskly.", "Vague", "banking", "syn_bank_vag_brisk_api"),
    ("Corporate cash-management dashboards should display consolidated balances across numerous global subsidiaries.", "Vague", "banking", "syn_bank_vag_num_subs"),
    ("Sanctions list refreshes must propagate swiftly across all regional payment nodes.", "Vague", "banking", "syn_bank_vag_swift_prop"),
    ("Cardholder dispute portals shall allow uploading several supporting documents per claim without lag.", "Vague", "banking", "syn_bank_vag_sev_docs"),
    ("Automated collateral valuation jobs need to finish reasonably quickly before market open.", "Vague", "banking", "syn_bank_vag_reas_quick"),
    ("Cryptographic random number generators for PIN issuance must provide high entropy under heavy load.", "Vague", "banking", "syn_bank_vag_high_ent"),

    # ==================== VAGUE: HEALTHCARE (33) ====================
    ("The electronic health record viewer must retrieve patient charts quickly during emergency room intake.", "Vague", "healthcare", "syn_hlth_vag_quick_ehr"),
    ("DICOM image streaming from cloud archives should render full-body CT slices rapidly on clinician workstations.", "Vague", "healthcare", "syn_hlth_vag_rapid_ct"),
    ("Vital-sign telemetry alarms must notify ward nurses promptly whenever heart rate anomalies appear.", "Vague", "healthcare", "syn_hlth_vag_prompt_alm"),
    ("The pharmacy dispensing module needs to cross-check drug interactions efficiently across large patient medication lists.", "Vague", "healthcare", "syn_hlth_vag_eff_drug"),
    ("Hospital scheduling software shall handle multiple clinic locations and high volumes of daily appointments.", "Vague", "healthcare", "syn_hlth_vag_multi_loc"),
    ("Telemedicine video feeds ought to preserve adequate audio and visual clarity over residential broadband.", "Vague", "healthcare", "syn_hlth_vag_adeq_vid"),
    ("As a lab technician, I need specimen tracking queries to complete in a timely manner during morning rounds.", "Vague", "healthcare", "syn_hlth_vag_timely_lab"),
    ("Patient portal databases must stay highly available so patients can view test results reliably.", "Vague", "healthcare", "syn_hlth_vag_high_avail"),
    ("Wearable ECG patches should sample cardiac waveforms frequently enough to detect brief arrhythmias.", "Vague", "healthcare", "syn_hlth_vag_freq_ecg"),
    ("Genomic alignment pipelines must utilize cluster nodes economically to reduce cloud compute overhead.", "Vague", "healthcare", "syn_hlth_vag_econ_gen"),
    ("Clinic check-in tablets shall synchronize offline intake forms shortly after network signal returns.", "Vague", "healthcare", "syn_hlth_vag_shortly_sync"),
    ("Clinical decision support rules ought to surface relevant sepsis warnings early without causing excessive alert fatigue.", "Vague", "healthcare", "syn_hlth_vag_early_sep"),
    ("The radiology reporting server must retain sufficient disk headroom to store busy imaging volumes.", "Vague", "healthcare", "syn_hlth_vag_suff_disk"),
    ("Insurance claim scrubbers should validate billing codes fast enough to keep front-desk queues moving.", "Vague", "healthcare", "syn_hlth_vag_fast_claim"),
    ("Hospital Wi-Fi infusion pumps need to transmit dosing updates reliably with minimal packet loss.", "Vague", "healthcare", "syn_hlth_vag_min_pkt"),
    ("Electronic prescribing interfaces must support numerous regional pharmacy networks simultaneously.", "Vague", "healthcare", "syn_hlth_vag_num_pharm"),
    ("Inpatient bed dashboards should refresh room cleanliness states often throughout shift changes.", "Vague", "healthcare", "syn_hlth_vag_often_bed"),
    ("Automated clinical trial matching algorithms must run smoothly across hundreds of thousands of patient records.", "Vague", "healthcare", "syn_hlth_vag_smooth_trial"),
    ("Pathology whole-slide viewers shall pan and zoom gigapixel scans with low latency on standard hospital PCs.", "Vague", "healthcare", "syn_hlth_vag_low_lat"),
    ("Medical device integration gateways must impose modest network bandwidth demands on legacy ICU subnets.", "Vague", "healthcare", "syn_hlth_vag_mod_bw"),
    ("Discharge summary templates ought to populate patient histories cleanly within an acceptable time.", "Vague", "healthcare", "syn_hlth_vag_accept_disch"),
    ("Blood-bank temperature monitors shall report excursions rapidly so fragile plasma units remain safe.", "Vague", "healthcare", "syn_hlth_vag_rapid_temp"),
    ("Patient intake OCR scanners must extract insurance card text accurately with high throughput.", "Vague", "healthcare", "syn_hlth_vag_high_tp"),
    ("Emergency triage apps should boot up fast on ruggedized ambulance tablets.", "Vague", "healthcare", "syn_hlth_vag_fast_boot"),
    ("FHIR search endpoints must paginate large observation histories efficiently without timing out.", "Vague", "healthcare", "syn_hlth_vag_eff_fhir"),
    ("Surgical scheduling engines need to optimize operating-room utilization tightly across several specialties.", "Vague", "healthcare", "syn_hlth_vag_sev_spec"),
    ("Remote glucose monitoring apps shall drain negligible smartphone battery over a typical workday.", "Vague", "healthcare", "syn_hlth_vag_neg_batt"),
    ("Audit trail queries conducted by privacy officers must execute in a reasonable amount of time.", "Vague", "healthcare", "syn_hlth_vag_reas_audit"),
    ("Public health surveillance feeds should aggregate county infection counts periodically with strong reliability.", "Vague", "healthcare", "syn_hlth_vag_per_feed"),
    ("Rehabilitation portal exercise videos must buffer swiftly even on older mobile devices.", "Vague", "healthcare", "syn_hlth_vag_swift_vid"),
    ("Prior authorization bots ought to check payer portals regularly for status updates.", "Vague", "healthcare", "syn_hlth_vag_reg_pa"),
    ("Clinical NLP de-identification jobs must scrub free-text physician notes thoroughly at scale.", "Vague", "healthcare", "syn_hlth_vag_scale_nlp"),
    ("Nurse call-bell integration services shall deliver room alerts without noticeable lag.", "Vague", "healthcare", "syn_hlth_vag_notic_lag"),

    # ==================== VAGUE: E-COMMERCE (33) ====================
    ("Product search autocomplete must suggest relevant SKUs rapidly as shoppers type.", "Vague", "e-commerce", "syn_ecom_vag_rapid_ac"),
    ("The storefront checkout flow needs to process credit card authorizations quickly to reduce cart abandonment.", "Vague", "e-commerce", "syn_ecom_vag_quick_pay"),
    ("Recommendation carousels shall compute personalized product rankings efficiently during peak traffic.", "Vague", "e-commerce", "syn_ecom_vag_eff_rec"),
    ("Flash sale servers must sustain high performance when large crowds buy limited-edition drops.", "Vague", "e-commerce", "syn_ecom_vag_high_perf"),
    ("Inventory stock counters across multiple regional warehouses ought to synchronize frequently.", "Vague", "e-commerce", "syn_ecom_vag_multi_wh"),
    ("Mobile product pages should display high-resolution gallery images with minimal wait time.", "Vague", "e-commerce", "syn_ecom_vag_min_wait"),
    ("Order tracking webhooks must update customer shipment timelines in a timely manner.", "Vague", "e-commerce", "syn_ecom_vag_timely_trk"),
    ("As a marketplace vendor, I want bulk CSV catalog uploads to validate and publish promptly.", "Vague", "e-commerce", "syn_ecom_vag_prompt_csv"),
    ("The payment microservice shall handle many simultaneous checkouts without degrading customer experience.", "Vague", "e-commerce", "syn_ecom_vag_many_chk"),
    ("Dynamic pricing jobs must recalculate competitor price adjustments regularly without heavy database load.", "Vague", "e-commerce", "syn_ecom_vag_reg_price"),
    ("Shopping cart sessions should persist reliably for a reasonable duration for guest browsers.", "Vague", "e-commerce", "syn_ecom_vag_reas_dur"),
    ("Return refund processing ought to settle back to buyer accounts shortly after warehouse inspection.", "Vague", "e-commerce", "syn_ecom_vag_shortly_ref"),
    ("Customer review filtering by star rating and verified purchase must return results within an acceptable time.", "Vague", "e-commerce", "syn_ecom_vag_accept_rev"),
    ("Warehouse barcode scanners need to maintain strong wireless connectivity across expansive fulfillment aisles.", "Vague", "e-commerce", "syn_ecom_vag_strong_wifi"),
    ("Gift registry pages shall support several concurrent contributors updating shared wishlists.", "Vague", "e-commerce", "syn_ecom_vag_sev_contrib"),
    ("Coupon validation rules must evaluate complex cart promotions with low computational latency.", "Vague", "e-commerce", "syn_ecom_vag_low_lat"),
    ("CDN edge caches should purge stale SKU pricing rapidly after merchant edits.", "Vague", "e-commerce", "syn_ecom_vag_rapid_purge"),
    ("Checkout fraud checks ought to score risky orders fast enough not to interrupt normal shoppers.", "Vague", "e-commerce", "syn_ecom_vag_fast_fraud"),
    ("Marketplace messaging portals shall archive numerous buyer-seller threads economically.", "Vague", "e-commerce", "syn_ecom_vag_econ_msg"),
    ("Email marketing triggers for back-in-stock alerts need to dispatch notifications swiftly once inventory arrives.", "Vague", "e-commerce", "syn_ecom_vag_swift_bis"),
    ("Subscription billing workers must scale gracefully to handle growing recurring member bases.", "Vague", "e-commerce", "syn_ecom_vag_scale_sub"),
    ("Shipping label generation APIs shall fetch carrier rates smoothly across multiple courier partners.", "Vague", "e-commerce", "syn_ecom_vag_smooth_lbl"),
    ("Merchant analytics dashboards ought to aggregate daily revenue trends briskly.", "Vague", "e-commerce", "syn_ecom_vag_brisk_dash"),
    ("Tax calculation lookups should return accurate jurisdictional rates with high uptime.", "Vague", "e-commerce", "syn_ecom_vag_high_up"),
    ("Mobile shopping apps must keep memory consumption lean on budget smartphones.", "Vague", "e-commerce", "syn_ecom_vag_lean_mem"),
    ("Loyalty point redemptions need to reflect updated balances almost instantaneously.", "Vague", "e-commerce", "syn_ecom_vag_almost_loy"),
    ("Image thumbnails uploaded by sellers should be compressed sufficiently for fast storefront rendering.", "Vague", "e-commerce", "syn_ecom_vag_suff_img"),
    ("Abandoned cart workers ought to scan stale sessions periodically throughout the day.", "Vague", "e-commerce", "syn_ecom_vag_per_cart"),
    ("Live inventory reservation locks must expire fairly quickly if shoppers abandon checkout.", "Vague", "e-commerce", "syn_ecom_vag_fairly_exp"),
    ("Search indexing pipelines shall ingest catalog changes continuously with modest server footprints.", "Vague", "e-commerce", "syn_ecom_vag_mod_idx"),
    ("Wholesale quote PDF generators need to render lengthy multi-page orders cleanly and fast.", "Vague", "e-commerce", "syn_ecom_vag_fast_pdf"),
    ("B2B approval workflows should route large purchase orders promptly to finance leads.", "Vague", "e-commerce", "syn_ecom_vag_prompt_b2b"),
    ("Checkout currency converters must maintain fresh exchange rates with adequate precision.", "Vague", "e-commerce", "syn_ecom_vag_adeq_fx"),

    # ==================== VAGUE: EDUCATION (33) ====================
    ("The learning management portal shall load course syllabi and lecture slides quickly during peak exam weeks.", "Vague", "education", "syn_edu_vag_quick_lms"),
    ("Automated code graders need to evaluate student submissions efficiently when hundreds of learners submit near deadlines.", "Vague", "education", "syn_edu_vag_eff_grad"),
    ("Online proctoring streams must operate smoothly with minimal bandwidth consumption in dormitories.", "Vague", "education", "syn_edu_vag_min_bw"),
    ("As a professor, I need gradebook exports for large lecture cohorts to complete within an acceptable time.", "Vague", "education", "syn_edu_vag_accept_gb"),
    ("University registration portals shall handle high concurrency when course enrollment opens.", "Vague", "education", "syn_edu_vag_high_conc"),
    ("Recorded lecture videos ought to start playback rapidly across multiple campus networks.", "Vague", "education", "syn_edu_vag_rapid_vid"),
    ("Plagiarism scanners must compare submitted essays against numerous academic sources in a timely manner.", "Vague", "education", "syn_edu_vag_timely_plag"),
    ("Discussion board searches should surface relevant Q&A threads promptly for students studying late.", "Vague", "education", "syn_edu_vag_prompt_disc"),
    ("Quiz autosave requests must run frequently enough so students rarely lose recent answers.", "Vague", "education", "syn_edu_vag_freq_quiz"),
    ("Campus shuttle tracking inside the student app ought to refresh bus locations regularly.", "Vague", "education", "syn_edu_vag_reg_bus"),
    ("Adaptive homework platforms shall generate personalized practice problems fast without stalling.", "Vague", "education", "syn_edu_vag_fast_adapt"),
    ("Scholarship matching engines must process large applicant pools economically overnight.", "Vague", "education", "syn_edu_vag_econ_schol"),
    ("Classroom attendance QR check-ins need to validate several hundred students simultaneously without bottlenecks.", "Vague", "education", "syn_edu_vag_sev_qr"),
    ("Digital library PDF viewers should render heavy textbook pages crisply with low latency.", "Vague", "education", "syn_edu_vag_low_pdf"),
    ("Degree audit calculators must fetch student transcript histories rapidly during advising appointments.", "Vague", "education", "syn_edu_vag_rapid_aud"),
    ("Virtual lab containers ought to spin up shortly after a learner launches an assignment.", "Vague", "education", "syn_edu_vag_shortly_lab"),
    ("Parent notification digests must maintain high deliverability across many email providers.", "Vague", "education", "syn_edu_vag_many_mail"),
    ("Closed-captioning pipelines for recorded seminars need to achieve sufficient transcription accuracy.", "Vague", "education", "syn_edu_vag_suff_cap"),
    ("Course waitlist promotion alerts should reach students swiftly before open seats fill.", "Vague", "education", "syn_edu_vag_swift_wait"),
    ("Alumni transcript verification portals must run reliably with high uptime year-round.", "Vague", "education", "syn_edu_vag_high_up"),
    ("Peer review assignment matchers ought to distribute essays fairly and quickly across large classes.", "Vague", "education", "syn_edu_vag_quick_peer"),
    ("Interactive whiteboard sessions in virtual classrooms shall sync strokes almost instantaneously.", "Vague", "education", "syn_edu_vag_almost_wb"),
    ("Campus space scheduling tools must resolve room conflicts across multiple departments briskly.", "Vague", "education", "syn_edu_vag_brisk_room"),
    ("Financial aid calculators need to evaluate household records accurately in a reasonable timeframe.", "Vague", "education", "syn_edu_vag_reas_aid"),
    ("Mobile campus flashcards should work offline and sync progress cleanly with modest data usage.", "Vague", "education", "syn_edu_vag_mod_data"),
    ("MOOC certificate generators must render verified PDFs rapidly once final grades lock.", "Vague", "education", "syn_edu_vag_rapid_cert"),
    ("Student advising chatbots ought to retrieve degree catalog rules fast during peak registration.", "Vague", "education", "syn_edu_vag_fast_bot"),
    ("Automated lecture indexing services shall process audio streams tightly with minimal server cost.", "Vague", "education", "syn_edu_vag_min_srv"),
    ("Research ethics portal uploads must handle large supporting appendices reliably.", "Vague", "education", "syn_edu_vag_large_up"),
    ("Exam seating randomizers should assign thousands of candidates smoothly before finals week.", "Vague", "education", "syn_edu_vag_smooth_seat"),
    ("SIS synchronization workers must keep enrollment rosters adequately current throughout add/drop week.", "Vague", "education", "syn_edu_vag_adeq_cur"),
    ("Language learning pronunciation drills need to evaluate audio clips swiftly on mid-tier tablets.", "Vague", "education", "syn_edu_vag_swift_pron"),
    ("Faculty rubric summaries shall aggregate section outcomes promptly at term end.", "Vague", "education", "syn_edu_vag_prompt_rub"),

    # ==================== VAGUE: IOT (33) ====================
    ("Edge gateways shall aggregate sensor telemetry efficiently before forwarding batches to the cloud.", "Vague", "iot", "syn_iot_vag_eff_edge"),
    ("Smart door locks must respond quickly when homeowners tap unlock in the mobile app.", "Vague", "iot", "syn_iot_vag_quick_lock"),
    ("Industrial vibration monitors need to detect abnormal bearing wear early enough to prevent downtime.", "Vague", "iot", "syn_iot_vag_early_vib"),
    ("Firmware OTA rollouts should deploy across multiple device fleets reliably without saturating local Wi-Fi.", "Vague", "iot", "syn_iot_vag_multi_ota"),
    ("Battery-powered agricultural probes must conserve power aggressively to achieve long field life.", "Vague", "iot", "syn_iot_vag_long_batt"),
    ("Telemetry ingestion brokers shall sustain high throughput across large numbers of connected sensors.", "Vague", "iot", "syn_iot_vag_high_tp"),
    ("Smart thermostats ought to adjust HVAC staging gradually to maintain comfortable room climates.", "Vague", "iot", "syn_iot_vag_grad_hvac"),
    ("Autonomous delivery robots must process LiDAR point clouds fast to avoid moving pedestrians.", "Vague", "iot", "syn_iot_vag_fast_lidar"),
    ("Cold-chain temperature loggers should sample ambient conditions frequently during long-haul freight transit.", "Vague", "iot", "syn_iot_vag_freq_cold"),
    ("Connected dashcams need to compress high-definition road footage tightly while retaining adequate visual detail.", "Vague", "iot", "syn_iot_vag_adeq_vid"),
    ("Substation grid controllers shall isolate short-circuit faults rapidly to protect downstream transformers.", "Vague", "iot", "syn_iot_vag_rapid_fault"),
    ("Wearable fitness trackers must sync step and sleep logs shortly after coming into smartphone range.", "Vague", "iot", "syn_iot_vag_shortly_ble"),
    ("LoRaWAN gateways ought to handle several thousand uplink frames cleanly in dense urban deployments.", "Vague", "iot", "syn_iot_vag_sev_lora"),
    ("Smart streetlamps should brighten promptly when vehicles or cyclists enter the roadway.", "Vague", "iot", "syn_iot_vag_prompt_lamp"),
    ("Warehouse AGVs must coordinate navigation paths smoothly to minimize aisle congestion.", "Vague", "iot", "syn_iot_vag_smooth_agv"),
    ("Water leak detectors need to dispatch homeowner push notifications in a timely manner.", "Vague", "iot", "syn_iot_vag_timely_leak"),
    ("Embedded device bootloaders shall verify firmware signatures swiftly with minimal RAM overhead.", "Vague", "iot", "syn_iot_vag_min_ram"),
    ("Time-series databases storing factory metrics must retain sufficient history for seasonal trend analysis.", "Vague", "iot", "syn_iot_vag_suff_hist"),
    ("EV charging stations ought to negotiate power sharing dynamically across multiple active bays.", "Vague", "iot", "syn_iot_vag_multi_ev"),
    ("Voice-activated smart speakers must wake and stream audio commands with low latency.", "Vague", "iot", "syn_iot_vag_low_lat"),
    ("Satellite ocean buoys shall transmit compressed weather packets economically over expensive links.", "Vague", "iot", "syn_iot_vag_econ_sat"),
    ("Factory safety light curtains need to halt robotic actuators almost instantaneously upon breach.", "Vague", "iot", "syn_iot_vag_almost_curt"),
    ("Smart irrigation valves should water turf zones periodically using reasonable moisture thresholds.", "Vague", "iot", "syn_iot_vag_reas_moist"),
    ("Predictive maintenance analytics must run regularly on edge GPUs with a lean memory footprint.", "Vague", "iot", "syn_iot_vag_lean_gpu"),
    ("Air quality monitors ought to calibrate optical dust sensors often to ensure decent accuracy.", "Vague", "iot", "syn_iot_vag_decent_acc"),
    ("Connected medical inhalers shall log actuation events reliably for a considerable duration offline.", "Vague", "iot", "syn_iot_vag_consid_dur"),
    ("Home Matter controllers must execute multi-room lighting scenes briskly when WAN is unreachable.", "Vague", "iot", "syn_iot_vag_brisk_mat"),
    ("Fleet GPS trackers need to wake from sleep rapidly once vehicle motion resumes.", "Vague", "iot", "syn_iot_vag_rapid_gps"),
    ("Drone collision-avoidance radar shall scan nearby airspace continuously with modest power draw.", "Vague", "iot", "syn_iot_vag_mod_pwr"),
    ("Smart parking cameras must recognize license plates accurately even under poor lighting.", "Vague", "iot", "syn_iot_vag_poor_light"),
    ("Remote wind-turbine SCADA links should tolerate transient packet drops gracefully without losing many samples.", "Vague", "iot", "syn_iot_vag_many_samp"),
    ("RFID portal gates at loading docks need to read tagged pallets swiftly as forklifts pass through.", "Vague", "iot", "syn_iot_vag_swift_rfid"),
    ("Aquaculture dissolved-oxygen probes must maintain high uptime in harsh saltwater environments.", "Vague", "iot", "syn_iot_vag_high_up"),

    # ==================== SUBJECTIVE: BANKING (33) ====================
    ("The mobile banking app shall offer a user-friendly interface for reviewing monthly spending categories.", "Subjective", "banking", "syn_bank_subj_uf"),
    ("Wealth management dashboards must look sleek, modern, and trustworthy to high-net-worth clients.", "Subjective", "banking", "syn_bank_subj_sleek"),
    ("Wire transfer approval screens should feel intuitive so finance officers make fewer navigation mistakes.", "Subjective", "banking", "syn_bank_subj_intuit"),
    ("Loan application forms need to be simple and convenient for first-time homebuyers to complete.", "Subjective", "banking", "syn_bank_subj_simp_conv"),
    ("Quarterly PDF investment reports shall feature an attractive, executive-ready visual layout.", "Subjective", "banking", "syn_bank_subj_attract"),
    ("As a branch teller, I want the customer lookup screen to be easy to learn with minimal training.", "Subjective", "banking", "syn_bank_subj_easy_learn"),
    ("Error alerts during failed card checkouts must read naturally and politely rather than sounding robotic.", "Subjective", "banking", "syn_bank_subj_polite"),
    ("The corporate treasury portal should present cash-flow charts in a clean, uncluttered format.", "Subjective", "banking", "syn_bank_subj_unclutt"),
    ("Mobile check deposit guidance overlays ought to feel effortless and reassuring to elderly customers.", "Subjective", "banking", "syn_bank_subj_effortless"),
    ("Digital banking branding across web and mobile clients shall project a conservative, professional appearance.", "Subjective", "banking", "syn_bank_subj_prof"),
    ("Savings goal trackers should motivate users with playful, pleasing micro-animations.", "Subjective", "banking", "syn_bank_subj_pleasing"),
    ("The open-banking consent flow must look transparent and comforting to privacy-conscious retail users.", "Subjective", "banking", "syn_bank_subj_comfort"),
    ("Fraud alert SMS wording needs to appear credible and immediately understandable to cardholders.", "Subjective", "banking", "syn_bank_subj_underst"),
    ("Credit card comparison tables on the public website shall be visually appealing and straightforward.", "Subjective", "banking", "syn_bank_subj_straight"),
    ("Passwordless passkey onboarding screens ought to feel seamless and frustration-free.", "Subjective", "banking", "syn_bank_subj_seamless"),
    ("Merchant settlement portals must provide convenient filtering tools that accountants find enjoyable.", "Subjective", "banking", "syn_bank_subj_enjoy"),
    ("Chatbot responses inside retail banking support should sound warm, helpful, and empathetic.", "Subjective", "banking", "syn_bank_subj_warm"),
    ("Investment portfolio pie charts need tasteful color combinations harmonious in dark and light themes.", "Subjective", "banking", "syn_bank_subj_tasteful"),
    ("The mortgage pre-qualification wizard shall guide applicants along a logical, common-sense path.", "Subjective", "banking", "syn_bank_subj_common"),
    ("ATM touchscreens must present familiar, self-explanatory icons for cash withdrawal and balance checks.", "Subjective", "banking", "syn_bank_subj_selfexp"),
    ("Foreign currency calculators ought to be super easy to locate on the travel-card landing page.", "Subjective", "banking", "syn_bank_subj_supereasy"),
    ("Risk compliance heatmaps should highlight exposures in an eye-catching yet refined style.", "Subjective", "banking", "syn_bank_subj_refined"),
    ("Customer onboarding welcome emails must strike an inviting, friendly tone.", "Subjective", "banking", "syn_bank_subj_friendly"),
    ("Commercial loan document uploaders need to appear polished and reassuring during sensitive submissions.", "Subjective", "banking", "syn_bank_subj_polished"),
    ("Stock trading watchlists shall offer effortless customization tailored to personal preferences.", "Subjective", "banking", "syn_bank_subj_pref"),
    ("Tax document download portals should be hassle-free for seasonal filers.", "Subjective", "banking", "syn_bank_subj_hassle"),
    ("Split-bill workflows in the P2P wallet ought to feel natural and engaging for younger users.", "Subjective", "banking", "syn_bank_subj_engaging"),
    ("Dispute submission pages must avoid intimidating legal jargon and keep explanations clear-sounding.", "Subjective", "banking", "syn_bank_subj_jargon"),
    ("Admin audit dashboards need an organized, pleasant aesthetic for daily analyst reviews.", "Subjective", "banking", "syn_bank_subj_aesthetic"),
    ("Biometric setup prompts should explain security benefits persuasively without annoying users.", "Subjective", "banking", "syn_bank_subj_annoy"),
    ("Financial literacy articles embedded in the app must look crisp, readable, and visually balanced.", "Subjective", "banking", "syn_bank_subj_balanced"),
    ("Account closure surveys ought to feel respectful and non-intrusive.", "Subjective", "banking", "syn_bank_subj_respect"),
    ("Private-client concierge messaging needs to deliver a premium, high-touch visual feel.", "Subjective", "banking", "syn_bank_subj_premium"),

    # ==================== SUBJECTIVE: HEALTHCARE (33) ====================
    ("The patient portal shall provide a user-friendly interface so seniors can view lab results effortlessly.", "Subjective", "healthcare", "syn_hlth_subj_uf"),
    ("Clinician EHR charting screens must feel intuitive and reduce visual clutter during busy rounds.", "Subjective", "healthcare", "syn_hlth_subj_intuit"),
    ("Telehealth waiting rooms ought to display calm, soothing visuals that help anxious patients relax.", "Subjective", "healthcare", "syn_hlth_subj_soothing"),
    ("Medication reminder notifications should adopt an encouraging, empathetic tone for chronic-care users.", "Subjective", "healthcare", "syn_hlth_subj_emp"),
    ("Pharmacy e-prescribing workflows need to be simple and convenient for family physicians.", "Subjective", "healthcare", "syn_hlth_subj_simp_conv"),
    ("Appointment booking calendars must appear clean, modern, and easy to read on small phones.", "Subjective", "healthcare", "syn_hlth_subj_modern"),
    ("As a ward nurse, I want shift-handoff summaries to use familiar, naturally understandable layouts.", "Subjective", "healthcare", "syn_hlth_subj_familiar"),
    ("Patient discharge instructions printed at checkout should look reassuring, well-organized, and friendly.", "Subjective", "healthcare", "syn_hlth_subj_friendly"),
    ("Radiology dark-room viewers need an aesthetically pleasing contrast palette easy on doctors' eyes.", "Subjective", "healthcare", "syn_hlth_subj_pleasing"),
    ("Symptom checker chatbots ought to communicate with warmth and compassion while avoiding cold jargon.", "Subjective", "healthcare", "syn_hlth_subj_warm"),
    ("Pediatric immunization trackers should incorporate playful, attractive illustrations appealing to parents.", "Subjective", "healthcare", "syn_hlth_subj_attract"),
    ("Hospital kiosk check-in flows must be self-explanatory enough for walk-in visitors.", "Subjective", "healthcare", "syn_hlth_subj_selfexp"),
    ("Mental health journaling apps need an inviting, stigma-free aesthetic.", "Subjective", "healthcare", "syn_hlth_subj_inviting"),
    ("Insurance explanation-of-benefits statements ought to read clearly and feel transparent to patients.", "Subjective", "healthcare", "syn_hlth_subj_transp"),
    ("Clinical trial recruitment portals shall project clinical credibility and a professional appearance.", "Subjective", "healthcare", "syn_hlth_subj_prof"),
    ("Physical therapy exercise video players must be effortless to navigate with one hand.", "Subjective", "healthcare", "syn_hlth_subj_effort"),
    ("Allergy alert popups should grab clinician attention gracefully without looking overly jarring.", "Subjective", "healthcare", "syn_hlth_subj_grace"),
    ("Lab order requisition screens need straightforward, common-sense grouping of blood panels.", "Subjective", "healthcare", "syn_hlth_subj_common"),
    ("Remote blood-pressure dashboards ought to feel comforting and empowering for home patients.", "Subjective", "healthcare", "syn_hlth_subj_empower"),
    ("Surgery prep checklists in the mobile app should present instructions in a gentle, digestible way.", "Subjective", "healthcare", "syn_hlth_subj_digest"),
    ("Electronic consent signatures must feel seamless and trustworthy to surgical candidates.", "Subjective", "healthcare", "syn_hlth_subj_seamless"),
    ("Dental imaging galleries need a polished presentation suitable for chairside patient consultations.", "Subjective", "healthcare", "syn_hlth_subj_polished"),
    ("Billing inquiry forms should be hassle-free and courteous when patients dispute charges.", "Subjective", "healthcare", "syn_hlth_subj_hassle"),
    ("Nutrition tracking widgets ought to offer pleasant daily summaries that motivate healthy habits.", "Subjective", "healthcare", "syn_hlth_subj_pleasant"),
    ("Nurse staffing calendars must look neat and balanced across crowded schedule grids.", "Subjective", "healthcare", "syn_hlth_subj_neat"),
    ("Caregiver collaboration feeds should feel cohesive and harmonious across mobile and desktop.", "Subjective", "healthcare", "syn_hlth_subj_harm"),
    ("Medical device setup wizards need simple, intuitive illustrations understandable without manuals.", "Subjective", "healthcare", "syn_hlth_subj_man"),
    ("Visitor badge kiosks ought to project a welcoming, orderly hospital lobby impression.", "Subjective", "healthcare", "syn_hlth_subj_welc"),
    ("Prescription refill buttons must be easy to spot and convenient to tap.", "Subjective", "healthcare", "syn_hlth_subj_spot"),
    ("Public health vaccination maps should look vibrant, crisp, and compelling to citizens.", "Subjective", "healthcare", "syn_hlth_subj_vibrant"),
    ("Pathology analytics portals need an uncluttered workspace suited for long diagnostic sessions.", "Subjective", "healthcare", "syn_hlth_subj_unclutt"),
    ("Hospital feedback surveys ought to feel respectful and non-burdensome after discharge.", "Subjective", "healthcare", "syn_hlth_subj_respect"),
    ("Sleep-apnea companion apps should display nightly trends in a serene, understated style.", "Subjective", "healthcare", "syn_hlth_subj_serene"),

    # ==================== SUBJECTIVE: E-COMMERCE (33) ====================
    ("The online storefront shall deliver an attractive, modern shopping experience that delights visitors.", "Subjective", "e-commerce", "syn_ecom_subj_attract"),
    ("Checkout workflows must be simple, convenient, and frictionless so buyers enjoy completing purchases.", "Subjective", "e-commerce", "syn_ecom_subj_simp_conv"),
    ("Product filtering sidebars ought to feel intuitive for shoppers browsing unfamiliar categories.", "Subjective", "e-commerce", "syn_ecom_subj_intuit"),
    ("Apparel lookbook galleries need a stylish, magazine-worthy presentation.", "Subjective", "e-commerce", "syn_ecom_subj_stylish"),
    ("Customer support chat messages should sound upbeat, friendly, and personable.", "Subjective", "e-commerce", "syn_ecom_subj_friendly"),
    ("Seller inventory dashboards must offer a clean, uncluttered interface easy for small merchants to learn.", "Subjective", "e-commerce", "syn_ecom_subj_clean"),
    ("Gift wrapping selectors at checkout ought to feel festive and appealing during holiday campaigns.", "Subjective", "e-commerce", "syn_ecom_subj_appeal"),
    ("Mobile product zoom gestures need to feel smooth, natural, and effortless.", "Subjective", "e-commerce", "syn_ecom_subj_effort"),
    ("Order confirmation pages should look polished and reassure first-time buyers.", "Subjective", "e-commerce", "syn_ecom_subj_polished"),
    ("Flash sale countdown banners must appear exciting and eye-catching without looking tacky.", "Subjective", "e-commerce", "syn_ecom_subj_tacky"),
    ("Size recommendation popups ought to be user-friendly and trustworthy for clothing shoppers.", "Subjective", "e-commerce", "syn_ecom_subj_uf"),
    ("Customer review cards need balanced typography that feels credible and easy to scan.", "Subjective", "e-commerce", "syn_ecom_subj_scan"),
    ("Luxury watch product pages shall convey prestige through refined, minimalist aesthetics.", "Subjective", "e-commerce", "syn_ecom_subj_minimal_aes"),
    ("Return initiation portals must feel hassle-free and sympathetic rather than punitive.", "Subjective", "e-commerce", "syn_ecom_subj_hassle"),
    ("Search result grids ought to maintain a pleasing visual rhythm across desktop and mobile.", "Subjective", "e-commerce", "syn_ecom_subj_rhythm"),
    ("Abandoned cart reminder emails should strike a playful, non-pushy tone.", "Subjective", "e-commerce", "syn_ecom_subj_pushy"),
    ("Loyalty tier badges need vibrant, collectible designs that excite repeat customers.", "Subjective", "e-commerce", "syn_ecom_subj_vibrant"),
    ("As a marketplace seller, I want onboarding guides to be self-explanatory and welcoming.", "Subjective", "e-commerce", "syn_ecom_subj_selfexp"),
    ("Payment method icons at checkout must look familiar and inspire instant buyer confidence.", "Subjective", "e-commerce", "syn_ecom_subj_famil"),
    ("Wholesale B2B catalog portals should project a sober, professional B2B appearance.", "Subjective", "e-commerce", "syn_ecom_subj_prof"),
    ("Live unboxing video embeds ought to integrate seamlessly into product descriptions.", "Subjective", "e-commerce", "syn_ecom_subj_seam"),
    ("Shopping cart drawers need crisp spacing and tasteful micro-interactions when items are added.", "Subjective", "e-commerce", "syn_ecom_subj_taste"),
    ("Promo code input boxes should be easy to notice without distracting from the primary pay button.", "Subjective", "e-commerce", "syn_ecom_subj_notice"),
    ("Custom engraving previews must appear realistic and charming before ordering.", "Subjective", "e-commerce", "syn_ecom_subj_charm"),
    ("Grocery delivery slot pickers ought to feel straightforward and stress-free on mobile.", "Subjective", "e-commerce", "syn_ecom_subj_stress"),
    ("Marketplace dispute notifications must adopt a balanced, diplomatic wording.", "Subjective", "e-commerce", "syn_ecom_subj_diplom"),
    ("Curated gift guides should feel thoughtful, inspiring, and enjoyable to browse.", "Subjective", "e-commerce", "syn_ecom_subj_enjoy"),
    ("Digital receipt emails need a neat, concise layout pleasant to archive.", "Subjective", "e-commerce", "syn_ecom_subj_neat"),
    ("Account preference centers ought to look transparent and respectful of shopper privacy.", "Subjective", "e-commerce", "syn_ecom_subj_transp"),
    ("Store locator maps must feel responsive and intuitive when zooming into neighborhoods.", "Subjective", "e-commerce", "syn_ecom_subj_map"),
    ("Subscription box customization flows need to be fun and effortless to tweak.", "Subjective", "e-commerce", "syn_ecom_subj_fun"),
    ("Vendor payout summaries should present numbers in a soothing, straightforward design.", "Subjective", "e-commerce", "syn_ecom_subj_straight"),
    ("Holiday homepage themes ought to balance warmth with brand elegance.", "Subjective", "e-commerce", "syn_ecom_subj_eleg"),

    # ==================== SUBJECTIVE: EDUCATION (33) ====================
    ("The student LMS dashboard shall provide a user-friendly, inviting hub for daily coursework.", "Subjective", "education", "syn_edu_subj_uf"),
    ("Course authoring tools must feel intuitive so non-technical faculty build modules comfortably.", "Subjective", "education", "syn_edu_subj_intuit"),
    ("Interactive math tutorials for elementary students ought to look colorful, playful, and engaging.", "Subjective", "education", "syn_edu_subj_playful"),
    ("Online exam interfaces need to look calm and distraction-free so test-takers feel at ease.", "Subjective", "education", "syn_edu_subj_calm"),
    ("Gradebook screens must be simple and convenient for teaching assistants to navigate.", "Subjective", "education", "syn_edu_subj_simp_conv"),
    ("University admissions portals should project academic prestige and a modern, polished look.", "Subjective", "education", "syn_edu_subj_polished"),
    ("Peer-review feedback prompts ought to encourage constructive, polite student critiques.", "Subjective", "education", "syn_edu_subj_polite"),
    ("As a parent, I want weekly progress reports to look clean, warm, and naturally understandable.", "Subjective", "education", "syn_edu_subj_warm"),
    ("Virtual study rooms need an appealing layout that fosters comfortable group collaboration.", "Subjective", "education", "syn_edu_subj_appeal"),
    ("Coding sandbox editors must feel familiar and pleasant for introductory CS freshmen.", "Subjective", "education", "syn_edu_subj_famil"),
    ("Course catalog search pages ought to be effortless to browse when planning semesters.", "Subjective", "education", "syn_edu_subj_effort"),
    ("Digital certificates awarded upon graduation must feature an elegant, dignified visual style.", "Subjective", "education", "syn_edu_subj_eleg"),
    ("Campus mobile maps should use crisp, attractive landmarks easy for newcomers to interpret.", "Subjective", "education", "syn_edu_subj_attract"),
    ("Discussion forum threads need neat visual hierarchy so long debates stay enjoyable to read.", "Subjective", "education", "syn_edu_subj_neat"),
    ("Automated tutor hints ought to sound encouraging and patient rather than condescending.", "Subjective", "education", "syn_edu_subj_patient"),
    ("Scholarship portals must present eligibility checklists in a clear-sounding, reassuring manner.", "Subjective", "education", "syn_edu_subj_reassur"),
    ("Language-learning flashcards should incorporate tasteful gamification that keeps learners motivated.", "Subjective", "education", "syn_edu_subj_taste"),
    ("Library discovery interfaces need to feel seamless and intuitive for undergraduate researchers.", "Subjective", "education", "syn_edu_subj_seam"),
    ("Syllabus templates ought to offer professional, cohesive formatting across departments.", "Subjective", "education", "syn_edu_subj_prof"),
    ("Attendance check-in screens must be self-explanatory for first-day attendees.", "Subjective", "education", "syn_edu_subj_selfexp"),
    ("Accessibility preference panels should feel empowering and respectful to neurodiverse learners.", "Subjective", "education", "syn_edu_subj_empower"),
    ("Academic advising calendars ought to make booking slots straightforward and stress-free.", "Subjective", "education", "syn_edu_subj_stress"),
    ("Alumni donor portals need an inspiring, visually compelling design.", "Subjective", "education", "syn_edu_subj_compel"),
    ("Lab safety quizzes must explain incorrect answers politely and persuasively.", "Subjective", "education", "syn_edu_subj_persuas"),
    ("Recorded lecture players should present slide transitions in a smooth, eye-pleasing way.", "Subjective", "education", "syn_edu_subj_pleas"),
    ("Faculty research profiles ought to appear refined and authoritative.", "Subjective", "education", "syn_edu_subj_refined"),
    ("Dormitory maintenance request apps need simple, common-sense categorization.", "Subjective", "education", "syn_edu_subj_common"),
    ("MOOC landing pages must look vibrant and exciting to prospective adult learners.", "Subjective", "education", "syn_edu_subj_vibrant"),
    ("Student financial aid letters should read empathetically and feel transparent.", "Subjective", "education", "syn_edu_subj_emp"),
    ("Classroom polling widgets ought to feel lively and effortless to answer during lectures.", "Subjective", "education", "syn_edu_subj_lively"),
    ("Capstone project showcases need an uncluttered gallery layout that highlights student work.", "Subjective", "education", "syn_edu_subj_unclutt"),
    ("Writing-center scheduling tools should feel welcoming and non-intimidating to shy freshmen.", "Subjective", "education", "syn_edu_subj_welc"),
    ("Mobile grade notifications must deliver feedback in a gentle, constructive tone.", "Subjective", "education", "syn_edu_subj_gentle"),

    # ==================== SUBJECTIVE: IOT (33) ====================
    ("The smart-home companion app shall offer a user-friendly, intuitive control deck for lighting scenes.", "Subjective", "iot", "syn_iot_subj_uf"),
    ("Wall-mounted smart thermostats must feature a sleek, minimalist aesthetic matching modern interiors.", "Subjective", "iot", "syn_iot_subj_sleek"),
    ("Voice assistant chimes on kitchen displays ought to sound pleasant, natural, and non-intrusive.", "Subjective", "iot", "syn_iot_subj_pleas"),
    ("Wearable fitness watches need comfortable, attractive watch-face designs appealing to daily commuters.", "Subjective", "iot", "syn_iot_subj_attract"),
    ("Smart doorbell mobile setup should be simple and effortless for non-technical homeowners.", "Subjective", "iot", "syn_iot_subj_simp"),
    ("Industrial SCADA control panels must present plant schematics in a clean, uncluttered visual style.", "Subjective", "iot", "syn_iot_subj_unclutt"),
    ("Connected vehicle infotainment screens ought to feel familiar and easy to glance at while parked.", "Subjective", "iot", "syn_iot_subj_famil"),
    ("Robot vacuum mapping editors should be convenient and fun for families to customize room names.", "Subjective", "iot", "syn_iot_subj_conv_fun"),
    ("Air quality indicator LEDs must glow softly in tasteful colors suitable for bedrooms.", "Subjective", "iot", "syn_iot_subj_taste"),
    ("Smart irrigation mobile dashboards ought to appear polished and immediately understandable to landscapers.", "Subjective", "iot", "syn_iot_subj_polished"),
    ("Fleet manager portals need an intuitive, common-sense layout for reviewing vehicle routes.", "Subjective", "iot", "syn_iot_subj_common"),
    ("Automated pet feeder apps should project a warm, playful personality.", "Subjective", "iot", "syn_iot_subj_playful"),
    ("Hospital smart-bed remotes must feel self-explanatory for recovering patients.", "Subjective", "iot", "syn_iot_subj_selfexp"),
    ("Energy-saving recommendations in smart meter portals ought to sound encouraging rather than preachy.", "Subjective", "iot", "syn_iot_subj_preachy"),
    ("Drone controller telemetry HUDs need a crisp, visually balanced layout.", "Subjective", "iot", "syn_iot_subj_bal"),
    ("Smart lock keypad illumination should look modern and refined at night.", "Subjective", "iot", "syn_iot_subj_modern"),
    ("Greenhouse monitoring tablets ought to be easy to learn for seasonal farm workers.", "Subjective", "iot", "syn_iot_subj_easy"),
    ("Baby monitor night-vision feeds must feel comforting and trustworthy to new parents.", "Subjective", "iot", "syn_iot_subj_comfort"),
    ("EV charger kiosk screens need straightforward, frustration-free guidance for travelers.", "Subjective", "iot", "syn_iot_subj_straight"),
    ("Wearable posture trainers ought to vibrate gently in a subtle, polite manner.", "Subjective", "iot", "syn_iot_subj_gentle"),
    ("Smart mirror interfaces should blend seamlessly into bathroom decor with tasteful widgets.", "Subjective", "iot", "syn_iot_subj_seam"),
    ("Factory floor Andon display boards must look authoritative, neat, and compelling.", "Subjective", "iot", "syn_iot_subj_neat"),
    ("Connected coffee-maker apps need effortless scheduling controls enjoyable to use before bed.", "Subjective", "iot", "syn_iot_subj_enjoy"),
    ("Security camera timeline scrubbers ought to feel fluid and satisfying on touchscreens.", "Subjective", "iot", "syn_iot_subj_satisfy"),
    ("Smart hearing-aid companion apps must present equalizer sliders in an approachable, friendly way.", "Subjective", "iot", "syn_iot_subj_friendly"),
    ("Maritime buoy telemetry portals need a sober, professional engineering aesthetic.", "Subjective", "iot", "syn_iot_subj_prof"),
    ("Indoor plant sensor alerts should use cheerful, empathetic messages when soil dries out.", "Subjective", "iot", "syn_iot_subj_cheer"),
    ("Smart bike-helmet turn signals ought to appear stylish and eye-catching to traffic.", "Subjective", "iot", "syn_iot_subj_stylish"),
    ("Building HVAC tenant portals must be hassle-free for office occupants adjusting comfort levels.", "Subjective", "iot", "syn_iot_subj_hassle"),
    ("Automated aquarium controllers need soothing, visually harmonious status rings.", "Subjective", "iot", "syn_iot_subj_sooth"),
    ("Cold-chain compliance reports exported from gateways ought to look executive-ready.", "Subjective", "iot", "syn_iot_subj_exec"),
    ("Connected treadmill consoles must offer vibrant, motivating scenery modes.", "Subjective", "iot", "syn_iot_subj_vibrant"),
    ("Smart garage openers should notify users with reassuring, clear-sounding confirmation prompts.", "Subjective", "iot", "syn_iot_subj_reassur"),

    # ==================== INCOMPLETE: BANKING (33) ====================
    ("The system shall freeze suspicious wire transfers when required by compliance analysts.", "Incomplete", "banking", "syn_bank_inc_when_req"),
    ("Cardholders may request temporary credit limit increases under suitable conditions.", "Incomplete", "banking", "syn_bank_inc_suit_cond"),
    ("High-value outgoing ACH batches must undergo additional verification if necessary.", "Incomplete", "banking", "syn_bank_inc_if_nec"),
    ("The banking portal shall support regional tax withholding forms, W-9, W-8BEN, etc.", "Incomplete", "banking", "syn_bank_inc_etc"),
    ("Transaction archival retention intervals for commercial loan files are TBD.", "Incomplete", "banking", "syn_bank_inc_tbd"),
    ("Overdraft fee calculation shall apply appropriate penalties according to account tier.", "Incomplete", "banking", "syn_bank_inc_approp"),
    ("Offline POS terminals must reconcile queued card authorizations upon regaining network access.", "Incomplete", "banking", "syn_bank_inc_offline_rec"),
    ("The fraud engine will escalate borderline risk scores to senior reviewers.", "Incomplete", "banking", "syn_bank_inc_esc_border"),
    ("International remittance corridors shall enforce currency limits where applicable.", "Incomplete", "banking", "syn_bank_inc_where_app"),
    ("Failed direct-debit settlements must be retried automatically until the clearing house responds.", "Incomplete", "banking", "syn_bank_inc_until_resp"),
    ("Customers exceeding the grace period on installment loans will incur late charges.", "Incomplete", "banking", "syn_bank_inc_grace"),
    ("The mobile wallet shall display localized legal disclosures depending on user region.", "Incomplete", "banking", "syn_bank_inc_dep_reg"),
    ("Treasury sweep thresholds can be overridden by authorized bank personnel as needed.", "Incomplete", "banking", "syn_bank_inc_as_needed"),
    ("Dormant accounts shall be closed or transferred to state custody after the statutory inactivity window.", "Incomplete", "banking", "syn_bank_inc_stat_win"),
    ("System administrators must configure multi-currency rounding rules in the [settlement module] configuration screen.", "Incomplete", "banking", "syn_bank_inc_placeholder"),
    ("If a clearing partner gateway becomes unavailable, the payment router shall reroute or queue payouts as appropriate.", "Incomplete", "banking", "syn_bank_inc_as_approp"),
    ("AML alerts will incorporate behavioral anomalies, velocity spikes, cross-border hops, and so on.", "Incomplete", "banking", "syn_bank_inc_and_so_on"),
    ("Loan officers may waive appraisal documentation for eligible preferred borrowers.", "Incomplete", "banking", "syn_bank_inc_elig"),
    ("Audit trail exports shall mask sensitive customer attributes prior to external auditor delivery.", "Incomplete", "banking", "syn_bank_inc_mask_sens"),
    ("The trading platform must halt automated order routing whenever market volatility crosses normal bounds.", "Incomplete", "banking", "syn_bank_inc_norm_bnds"),
    ("Card PIN reset flows shall issue temporary credentials via verified channels where possible.", "Incomplete", "banking", "syn_bank_inc_where_poss"),
    ("Open-banking API rate limits will scale according to partner subscription tier.", "Incomplete", "banking", "syn_bank_inc_tier_lim"),
    ("The chargeback portal shall notify merchants of incoming disputes within the standard notice window.", "Incomplete", "banking", "syn_bank_inc_std_win"),
    ("Account aggregation connectors must refresh external bank balances periodically or on user demand.", "Incomplete", "banking", "syn_bank_inc_or_demand"),
    ("Escrow disbursement approvals require sign-off from designated stakeholders prior to payout.", "Incomplete", "banking", "syn_bank_inc_desig_stake"),
    ("Cryptographic key rotation for vault databases will follow corporate infosec schedules.", "Incomplete", "banking", "syn_bank_inc_corp_sched"),
    ("Branch cash drawers exceeding preset cash limits must trigger armored pickup requests.", "Incomplete", "banking", "syn_bank_inc_preset"),
    ("Digital check signatures shall be validated against reference signatures stored on file.", "Incomplete", "banking", "syn_bank_inc_ref_sig"),
    ("Mortgage rate-lock extensions may be granted in exceptional circumstances upon manager review.", "Incomplete", "banking", "syn_bank_inc_except"),
    ("The core ledger shall archive historical journal entries to cold storage prior to permanent deletion.", "Incomplete", "banking", "syn_bank_inc_cold_del"),
    ("Third-party wealth advisors can access client holdings using role scopes defined in Appendix X.", "Incomplete", "banking", "syn_bank_inc_appx"),
    ("Real-time payment sanctions filters must quarantine flagged transfers pending manual disposition.", "Incomplete", "banking", "syn_bank_inc_pend_disp"),
    ("Mobile push alerts for card spend can be customized by the cardholder for certain transaction categories.", "Incomplete", "banking", "syn_bank_inc_certain"),

    # ==================== INCOMPLETE: HEALTHCARE (33) ====================
    ("The EHR shall alert attending clinicians if necessary when abnormal lab panels arrive.", "Incomplete", "healthcare", "syn_hlth_inc_if_nec"),
    ("Patient consent forms must be re-collected when required by state privacy rules.", "Incomplete", "healthcare", "syn_hlth_inc_when_req"),
    ("Telehealth sessions will automatically downgrade video bitrates under suitable network conditions.", "Incomplete", "healthcare", "syn_hlth_inc_suit_cond"),
    ("Patient intake forms shall capture demographic fields including name, address, emergency contact, etc.", "Incomplete", "healthcare", "syn_hlth_inc_etc"),
    ("Exact cold-storage retention policies for pediatric radiology archives remain TBD.", "Incomplete", "healthcare", "syn_hlth_inc_tbd"),
    ("Clinical staff shall receive appropriate training before accessing controlled-substance prescribing screens.", "Incomplete", "healthcare", "syn_hlth_inc_approp"),
    ("Offline ambulance tablets must synchronize patient care reports once connectivity stabilizes.", "Incomplete", "healthcare", "syn_hlth_inc_off_sync"),
    ("Triage prioritization alerts will escalate deteriorating ICU patients to senior medical staff.", "Incomplete", "healthcare", "syn_hlth_inc_esc_staff"),
    ("Prescription refills for maintenance drugs may be auto-approved where permitted by clinic policy.", "Incomplete", "healthcare", "syn_hlth_inc_where_perm"),
    ("Laboratory specimen samples falling outside acceptable transport ranges must be quarantined.", "Incomplete", "healthcare", "syn_hlth_inc_quar"),
    ("Discharge medication instructions shall be translated into the patient's primary language as needed.", "Incomplete", "healthcare", "syn_hlth_inc_as_needed"),
    ("Hospital billing modules must apply regional insurance co-pay overrides depending on plan type.", "Incomplete", "healthcare", "syn_hlth_inc_dep_plan"),
    ("Bedside monitor waveforms will be buffered locally in the event of temporary server downtime.", "Incomplete", "healthcare", "syn_hlth_inc_srv_down"),
    ("Patient portal messages containing urgent keywords should be routed to the appropriate care team.", "Incomplete", "healthcare", "syn_hlth_inc_approp_team"),
    ("Immunization schedules shall reference vaccine guidelines configured in the [clinical rules] table.", "Incomplete", "healthcare", "syn_hlth_inc_placeholder"),
    ("Surgical schedule conflicts must be resolved manually or automatically as appropriate.", "Incomplete", "healthcare", "syn_hlth_inc_as_approp"),
    ("Medical device telemetry logs shall record vitals such as SpO2, heart rate, blood pressure, and so on.", "Incomplete", "healthcare", "syn_hlth_inc_and_so_on"),
    ("Research coordinators may export de-identified trial cohorts for eligible approved studies.", "Incomplete", "healthcare", "syn_hlth_inc_elig"),
    ("PHI audit logs must be purged after the regulatory preservation period expires.", "Incomplete", "healthcare", "syn_hlth_inc_purge"),
    ("Wearable fall detectors shall contact emergency responders unless the patient cancels the alert.", "Incomplete", "healthcare", "syn_hlth_inc_cancel_win"),
    ("Pharmacy inventory thresholds must trigger automated distributor reorders when stock drops below preset minimums.", "Incomplete", "healthcare", "syn_hlth_inc_preset"),
    ("Pathology addenda may be appended to signed reports by authorized laboratory personnel.", "Incomplete", "healthcare", "syn_hlth_inc_auth_pers"),
    ("Outpatient appointment reminders will dispatch via SMS, voice call, or email where possible.", "Incomplete", "healthcare", "syn_hlth_inc_where_poss"),
    ("Organ-transplant matching alerts shall prioritize urgent recipients according to clinical urgency tiers.", "Incomplete", "healthcare", "syn_hlth_inc_tiers"),
    ("Clinician session timeouts may be extended in operating rooms during active procedures.", "Incomplete", "healthcare", "syn_hlth_inc_or_ext"),
    ("Genomic variant pipelines must apply quality filters before surfacing findings to geneticists.", "Incomplete", "healthcare", "syn_hlth_inc_qfilt"),
    ("Insurance prior-authorization attachments will include clinical notes, imaging summaries, among other records.", "Incomplete", "healthcare", "syn_hlth_inc_among"),
    ("Blood-bank units nearing expiration shall be flagged for priority clinical allocation.", "Incomplete", "healthcare", "syn_hlth_inc_near_exp"),
    ("Nurse call-bell escalations will page backup responders if the primary nurse does not respond.", "Incomplete", "healthcare", "syn_hlth_inc_no_resp"),
    ("Tele-ICU video cameras may be muted temporarily by patients under certain privacy protocols.", "Incomplete", "healthcare", "syn_hlth_inc_certain"),
    ("Hospital disaster mode shall disable non-essential EHR modules to preserve core care workflows.", "Incomplete", "healthcare", "syn_hlth_inc_noness"),
    ("Clinical trial blinding codes can only be broken by designated safety officers in emergencies.", "Incomplete", "healthcare", "syn_hlth_inc_emerg"),
    ("Specimen transport couriers must log chain-of-custody handoffs at required checkpoints.", "Incomplete", "healthcare", "syn_hlth_inc_req_chk"),

    # ==================== INCOMPLETE: E-COMMERCE (33) ====================
    ("The checkout service shall display alternative payment options if necessary during gateway maintenance.", "Incomplete", "e-commerce", "syn_ecom_inc_if_nec"),
    ("High-risk marketplace orders must undergo manual verification when required by fraud ops.", "Incomplete", "e-commerce", "syn_ecom_inc_when_req"),
    ("Promotional banner widgets will personalize product recommendations under suitable browsing conditions.", "Incomplete", "e-commerce", "syn_ecom_inc_suit_cond"),
    ("Marketplace sellers must supply product metadata such as brand, dimensions, weight, material, etc.", "Incomplete", "e-commerce", "syn_ecom_inc_etc"),
    ("Maximum SKU media upload quotas per storefront vendor tier are currently TBD.", "Incomplete", "e-commerce", "syn_ecom_inc_tbd"),
    ("Order cancellation requests shall apply appropriate restocking fees based on item category.", "Incomplete", "e-commerce", "syn_ecom_inc_approp"),
    ("Flash sale inventory holds will automatically release back to stock after a brief inactivity period.", "Incomplete", "e-commerce", "syn_ecom_inc_brief_inact"),
    ("Unresolved buyer-seller disputes must escalate to marketplace trust-and-safety specialists.", "Incomplete", "e-commerce", "syn_ecom_inc_esc_disp"),
    ("International duties and customs fees shall be calculated at checkout where applicable.", "Incomplete", "e-commerce", "syn_ecom_inc_where_app"),
    ("Failed subscription renewals will be retried by the billing worker until payment succeeds or expires.", "Incomplete", "e-commerce", "syn_ecom_inc_until_succ"),
    ("Seller payouts may be delayed if return rates exceed platform quality thresholds.", "Incomplete", "e-commerce", "syn_ecom_inc_qual_thresh"),
    ("Storefront shipping calculators shall display regional carrier methods depending on destination.", "Incomplete", "e-commerce", "syn_ecom_inc_dep_dest"),
    ("Customer loyalty points can be redeemed for merchandise or partner vouchers as needed.", "Incomplete", "e-commerce", "syn_ecom_inc_as_needed"),
    ("Abandoned cart reminder intervals shall be configured in the [marketing config] administration panel.", "Incomplete", "e-commerce", "syn_ecom_inc_placeholder"),
    ("Damaged return claims may be refunded immediately or routed for warehouse inspection as appropriate.", "Incomplete", "e-commerce", "syn_ecom_inc_as_approp"),
    ("Marketplace catalogs must support digital items, physical goods, gift subscriptions, and so on.", "Incomplete", "e-commerce", "syn_ecom_inc_and_so_on"),
    ("VIP wholesale discounts apply only to qualifying bulk orders placed by verified accounts.", "Incomplete", "e-commerce", "syn_ecom_inc_qual_bulk"),
    ("Guest checkout carts shall be purged from temporary caches after an idle retention window.", "Incomplete", "e-commerce", "syn_ecom_inc_idle_ret"),
    ("The search ranker must demote listings whose fulfillment metrics fall below standard expectations.", "Incomplete", "e-commerce", "syn_ecom_inc_std_exp"),
    ("Split shipments will notify customers via email or SMS where possible.", "Incomplete", "e-commerce", "syn_ecom_inc_where_poss"),
    ("Price-drop alerts shall throttle duplicate messages during volatile vendor repricing.", "Incomplete", "e-commerce", "syn_ecom_inc_throt_vol"),
    ("Courier tracking webhooks will update order statuses to reflect intermediate transit milestones.", "Incomplete", "e-commerce", "syn_ecom_inc_inter_mil"),
    ("Product review moderation filters shall flag profanity, spam links, competitor mentions, among others.", "Incomplete", "e-commerce", "syn_ecom_inc_among"),
    ("Warehouse pick-lists must prioritize expedited orders ahead of standard ground shipments.", "Incomplete", "e-commerce", "syn_ecom_inc_prior_exp"),
    ("Gift cards purchased in promotional bundles expire according to applicable regional consumer laws.", "Incomplete", "e-commerce", "syn_ecom_inc_reg_law"),
    ("Live chat escalations from automated bots should connect shoppers to available support agents.", "Incomplete", "e-commerce", "syn_ecom_inc_avail_agt"),
    ("Merchant API keys must be rotated periodically to maintain marketplace security compliance.", "Incomplete", "e-commerce", "syn_ecom_inc_rot_per"),
    ("Back-in-stock notifications will be batched so eager subscribers receive alerts fairly.", "Incomplete", "e-commerce", "syn_ecom_inc_batch_fair"),
    ("Tax-exempt institutional buyers must upload valid certificates before placing orders.", "Incomplete", "e-commerce", "syn_ecom_inc_val_cert"),
    ("B2B purchase orders exceeding departmental budgets require secondary approval before dispatch.", "Incomplete", "e-commerce", "syn_ecom_inc_sec_app"),
    ("Fulfillment centers can reroute delayed packages to alternate carriers during peak congestion.", "Incomplete", "e-commerce", "syn_ecom_inc_alt_car"),
    ("Dynamic pricing engines shall cap automated markdowns within preset margin guardrails.", "Incomplete", "e-commerce", "syn_ecom_inc_preset"),
    ("Product bundle inventory must deduct component SKUs properly when stock levels change.", "Incomplete", "e-commerce", "syn_ecom_inc_prop"),

    # ==================== INCOMPLETE: EDUCATION (33) ====================
    ("The LMS shall permit instructors to extend assignment deadlines if necessary for individual learners.", "Incomplete", "education", "syn_edu_inc_if_nec"),
    ("Proctoring flags must trigger manual exam review when required by departmental policy.", "Incomplete", "education", "syn_edu_inc_when_req"),
    ("Students may switch lab sections online under suitable enrollment conditions.", "Incomplete", "education", "syn_edu_inc_suit_cond"),
    ("Course export archives shall package syllabi, lecture decks, quiz banks, discussion logs, etc.", "Incomplete", "education", "syn_edu_inc_etc"),
    ("Maximum storage quotas per student portfolio workspace are currently TBD.", "Incomplete", "education", "syn_edu_inc_tbd"),
    ("Plagiarism alerts shall notify appropriate academic integrity officers upon threshold breach.", "Incomplete", "education", "syn_edu_inc_approp"),
    ("Offline mobile course downloads will sync quiz progress once campus Wi-Fi reconnects.", "Incomplete", "education", "syn_edu_inc_off_sync"),
    ("Grade appeals submitted by students must escalate to departmental review committees.", "Incomplete", "education", "syn_edu_inc_esc_comm"),
    ("Closed captions for uploaded seminar videos shall be reviewed manually where possible.", "Incomplete", "education", "syn_edu_inc_where_poss"),
    ("Virtual lab containers will remain active until the student finishes or the session times out.", "Incomplete", "education", "syn_edu_inc_until_to"),
    ("Late submission penalties may be waived for documented medical or family emergencies.", "Incomplete", "education", "syn_edu_inc_waived"),
    ("Transcript issuance fees shall vary depending on student enrollment status and delivery mode.", "Incomplete", "education", "syn_edu_inc_dep_mode"),
    ("Teaching assistants can be granted grading permissions across course sections as needed.", "Incomplete", "education", "syn_edu_inc_as_needed"),
    ("Prerequisite waiver rules must be maintained inside the [registrar rules] module.", "Incomplete", "education", "syn_edu_inc_placeholder"),
    ("Course waitlist offers will advance automatically or require advisor approval as appropriate.", "Incomplete", "education", "syn_edu_inc_as_approp"),
    ("Student portfolios should support research papers, slide decks, code notebooks, and so on.", "Incomplete", "education", "syn_edu_inc_and_so_on"),
    ("Scholarship renewal audits must evaluate academic standing for eligible recipients.", "Incomplete", "education", "syn_edu_inc_elig"),
    ("Inactive guest audit accounts shall be archived prior to semester rollover.", "Incomplete", "education", "syn_edu_inc_arch_roll"),
    ("Autograder sandboxes must terminate runaway student code exceeding normal resource limits.", "Incomplete", "education", "syn_edu_inc_norm_lim"),
    ("Library course reserves shall enforce copyright viewing limits where applicable.", "Incomplete", "education", "syn_edu_inc_where_app"),
    ("Disability accommodations may adjust exam durations or display formats for qualifying students.", "Incomplete", "education", "syn_edu_inc_qual_stu"),
    ("Attendance check-in tolerances will be configured by individual instructors for their classes.", "Incomplete", "education", "syn_edu_inc_ind_inst"),
    ("Degree audit reports shall flag missing electives, capstone credits, lab hours, among other items.", "Incomplete", "education", "syn_edu_inc_among"),
    ("Faculty sabbatical workflows must route leave requests through appropriate university approvers.", "Incomplete", "education", "syn_edu_inc_approp_app"),
    ("Alumni email forwarding addresses expire after an institutional transition period.", "Incomplete", "education", "syn_edu_inc_trans_per"),
    ("Peer review rubrics can randomize reviewer assignments while respecting conflict-of-interest rules.", "Incomplete", "education", "syn_edu_inc_coi"),
    ("Campus emergency notifications will target affected buildings or entire campuses based on incident severity.", "Incomplete", "education", "syn_edu_inc_inc_sev"),
    ("Research IRB ethics protocols require periodic renewal reviews before expiration.", "Incomplete", "education", "syn_edu_inc_per_ren"),
    ("Automated grading scripts should grant partial credit for near-matching outputs under certain criteria.", "Incomplete", "education", "syn_edu_inc_certain"),
    ("Classroom AV equipment reservations may be canceled by facilities staff during priority events.", "Incomplete", "education", "syn_edu_inc_prio_evt"),
    ("Student discussion posts violating community guidelines must be quarantined pending review.", "Incomplete", "education", "syn_edu_inc_pend_rev"),
    ("MOOC completion badges shall unlock once learners satisfy minimum participation benchmarks.", "Incomplete", "education", "syn_edu_inc_bench"),
    ("Parent portal permissions must restrict grade visibility once students reach legal adulthood.", "Incomplete", "education", "syn_edu_inc_adult"),

    # ==================== INCOMPLETE: IOT (33) ====================
    ("Edge nodes shall buffer sensor readings locally if necessary during uplink congestion.", "Incomplete", "iot", "syn_iot_inc_if_nec"),
    ("OTA firmware updates must pause automatically when required by active industrial operations.", "Incomplete", "iot", "syn_iot_inc_when_req"),
    ("Smart HVAC schedules will enter eco-saving setbacks under suitable occupancy conditions.", "Incomplete", "iot", "syn_iot_inc_suit_cond"),
    ("Fleet telematics units shall report diagnostics including RPM, fuel level, coolant temp, DTC codes, etc.", "Incomplete", "iot", "syn_iot_inc_etc"),
    ("Maximum offline ring-buffer capacities for agricultural gateway flash storage are TBD.", "Incomplete", "iot", "syn_iot_inc_tbd"),
    ("Predictive vibration models must raise appropriate maintenance alerts on anomalous bearings.", "Incomplete", "iot", "syn_iot_inc_approp"),
    ("Disconnected wearable trackers shall reconcile step logs once Bluetooth pairing is restored.", "Incomplete", "iot", "syn_iot_inc_ble_rec"),
    ("Critical cold-chain temperature breaches must escalate to regional facility directors.", "Incomplete", "iot", "syn_iot_inc_esc_dir"),
    ("Smart streetlights shall dim dynamically during late-night hours where permitted by municipal code.", "Incomplete", "iot", "syn_iot_inc_where_perm"),
    ("Autonomous irrigation valves will remain open until soil saturation stabilizes.", "Incomplete", "iot", "syn_iot_inc_until_stab"),
    ("EV fast chargers may throttle power delivery dynamically depending on transformer load.", "Incomplete", "iot", "syn_iot_inc_dep_load"),
    ("Drone geofence polygons can be updated remotely by authorized fleet dispatchers as needed.", "Incomplete", "iot", "syn_iot_inc_as_needed"),
    ("Device provisioning scripts shall inject root certificates from the [PKI endpoint] service.", "Incomplete", "iot", "syn_iot_inc_placeholder"),
    ("Bootloaders must execute factory diagnostics or revert to backup banks as appropriate.", "Incomplete", "iot", "syn_iot_inc_as_approp"),
    ("Smart home hubs shall support Matter, Zigbee, Thread, BLE mesh devices, and so on.", "Incomplete", "iot", "syn_iot_inc_and_so_on"),
    ("Sensors reporting metrics outside normal calibration bounds must be flagged and isolated.", "Incomplete", "iot", "syn_iot_inc_cal_bnds"),
    ("Firmware rollback timers can be deferred by plant supervisors during scheduled production runs.", "Incomplete", "iot", "syn_iot_inc_defer"),
    ("Dashcam event clips shall overwrite older segments once storage reaches capacity limits.", "Incomplete", "iot", "syn_iot_inc_cap_lim"),
    ("Smart water meters must detect suspected pipe leaks and alert homeowners where possible.", "Incomplete", "iot", "syn_iot_inc_where_poss"),
    ("Substation protection relays shall trip circuit breakers within standard fault-clearing intervals.", "Incomplete", "iot", "syn_iot_inc_std_int"),
    ("Battery-powered trackers must reduce GPS polling cadence once battery enters low-power territory.", "Incomplete", "iot", "syn_iot_inc_low_pwr"),
    ("Robotic safety curtains shall lock equipment until an operator clears the hazard.", "Incomplete", "iot", "syn_iot_inc_clr_haz"),
    ("Telemetry compression routines must discard redundant status flags, debug counters, among other fields.", "Incomplete", "iot", "syn_iot_inc_among"),
    ("Warehouse AGVs should reroute around temporary aisle blockages using local coordination rules.", "Incomplete", "iot", "syn_iot_inc_loc_rule"),
    ("Medical fridge RFID readers will verify cold-room inventory periodically or after door events.", "Incomplete", "iot", "syn_iot_inc_or_door"),
    ("Certificate revocation lists on edge brokers must sync before stale credentials become risky.", "Incomplete", "iot", "syn_iot_inc_crl_sync"),
    ("Smart door locks shall grant temporary guest PINs subject to host-defined validity constraints.", "Incomplete", "iot", "syn_iot_inc_host_val"),
    ("Marine buoy sensors must switch to emergency satellite beacons under extreme storm alerts.", "Incomplete", "iot", "syn_iot_inc_storm"),
    ("Air quality monitors shall purge optical chambers following prolonged particulate exposure.", "Incomplete", "iot", "syn_iot_inc_prol_exp"),
    ("Smart parking sensors can calibrate baseline magnetic fields automatically during empty periods.", "Incomplete", "iot", "syn_iot_inc_empty_per"),
    ("Industrial CNC controllers must pause tool paths if coolant telemetry exhibits unexpected anomalies.", "Incomplete", "iot", "syn_iot_inc_unexp"),
    ("Satellite asset trackers shall disable non-essential radios during extended storage modes.", "Incomplete", "iot", "syn_iot_inc_noness"),
    ("Edge gateways will forward security intrusion events to upstream SIEM collectors.", "Incomplete", "iot", "syn_iot_inc_siem"),
]


# ---------------------------------------------------------------------------
# 3. Separate Handwritten Test Set (80 realistic requirements: 20 per class)
#    Written in genuinely distinct engineering styles (API specs, DevOps/SRE
#    SLAs, clinical regulatory memos, hardware/embedded notes, legacy CRs).
#    32 rows (8 per class) intentionally avoid obvious cliché trigger keywords
#    (`avoids_obvious_keywords=True`) to test generalization beyond memorization.
#    Format: (text, label, domain, pattern_group, avoids_obvious_keywords)
# ---------------------------------------------------------------------------
HANDWRITTEN_TEST_SET: list[tuple[str, str, str, str, bool]] = [
    # ==================== HANDWRITTEN: CLEAR (20: 12 standard + 8 keyword-light) ====================
    ("API Gateway Route /v1/payments must enforce idempotency keys via UUIDv4 headers and return HTTP 409 on payload mismatch within 150 ms.", "Clear", "banking", "hw_clr_01", False),
    ("Nightly database backups of the clinical EHR cluster shall complete between 01:00 and 03:00 UTC using AES-256 encryption with automated restore drills every Sunday.", "Clear", "healthcare", "hw_clr_02", False),
    ("Cart discount stacking is strictly prohibited; applying a second promo code replaces the active code and recalculates subtotal to two decimal places.", "Clear", "e-commerce", "hw_clr_03", False),
    ("Canvas gradebook synchronization via REST API shall complete within 30 seconds for sections up to 250 enrolled learners.", "Clear", "education", "hw_clr_04", False),
    ("BLE beacons mounted on hospital infusion carts must broadcast Eddystone-UID frames every 500 milliseconds at -12 dBm TX power.", "Clear", "iot", "hw_clr_05", False),
    ("Passwordless magic login tokens generated for customer accounts shall be 256-bit random values valid for a single use within 10 minutes.", "Clear", "enterprise_it", "hw_clr_06", False),
    ("When Kubernetes pod CPU utilization exceeds 75% for 120 consecutive seconds, the HorizontalPodAutoscaler shall scale replicas up to a ceiling of 16.", "Clear", "enterprise_it", "hw_clr_07", False),
    ("ACH return codes R01 and R09 received from the Federal Reserve gateway must automatically mark the linked funding bank unverified within 60 seconds.", "Clear", "banking", "hw_clr_08", False),
    ("Emergency triage bracelets printed with QR barcodes must scan accurately at distances between 10 cm and 35 cm under 300-lux fluorescent lighting.", "Clear", "healthcare", "hw_clr_09", False),
    ("Marketplace vendor settlement CSV reports shall follow ISO 8601 date formatting and balance gross sales minus fees and refunds to exact cent precision.", "Clear", "e-commerce", "hw_clr_10", False),
    ("Exam proctoring clients must upload 1-frame-per-second JPEG snapshots over HTTPS and retain encrypted archives for exactly 45 days post-exam.", "Clear", "education", "hw_clr_11", False),
    ("Smart meter firmware partitions shall allocate 512 KB each for A/B slots and verify CRC-32 plus Ed25519 signatures prior to swap.", "Clear", "iot", "hw_clr_12", False),
    # 8 keyword-light Clear examples (varied syntax, no cliché "within X seconds / 99%" template)
    ("Every failed login attempt increments a per-account counter, and five consecutive failures within 15 minutes lock the account for 30 minutes.", "Clear", "enterprise_it", "hw_clr_kl_01", True),
    ("Uploaded DICOM images exceeding 50 MB or failing CRC-32 verification must be rejected with HTTP status 422 before storage.", "Clear", "healthcare", "hw_clr_kl_02", True),
    ("Nightly reconciliation compares ledger entries against settlement files by UTC date and halts payout dispatch if any net variance exceeds $0.01.", "Clear", "banking", "hw_clr_kl_03", True),
    ("When room CO2 concentration reaches or exceeds 1,200 ppm for two consecutive 60-second readings, the HVAC controller opens the fresh-air damper to 100%.", "Clear", "iot", "hw_clr_kl_04", True),
    ("Student grade exports must encode UTF-8 CSV using RFC 4180 quoting and exclude withdrawn enrollments whose drop timestamp precedes the census date.", "Clear", "education", "hw_clr_kl_05", True),
    ("The REST endpoint POST /v2/orders must return an idempotent 201 Created JSON payload containing order_id within 400 ms at the 95th percentile under 200 RPS.", "Clear", "e-commerce", "hw_clr_kl_06", True),
    ("All PHI fields stored in PostgreSQL must be encrypted at rest with AES-256-GCM using keys rotated every 90 days via the KMS.", "Clear", "healthcare", "hw_clr_kl_07", True),
    ("If the primary GNSS fix is lost for more than 3.0 seconds while speed exceeds 5 km/h, the tracker logs event code E-GNSS-04 and switches to cellular triangulation.", "Clear", "iot", "hw_clr_kl_08", True),

    # ==================== HANDWRITTEN: VAGUE (20: 12 standard + 8 keyword-light) ====================
    ("The Kubernetes ingress controller must route incoming microservices traffic quickly during traffic bursts.", "Vague", "enterprise_it", "hw_vag_01", False),
    ("Claims adjudication batch pipelines need to run efficiently overnight without consuming excessive cluster RAM.", "Vague", "healthcare", "hw_vag_02", False),
    ("Instant payout endpoints should process debit-card disbursements fast enough for gig workers.", "Vague", "banking", "hw_vag_03", False),
    ("Catalog elastic search clusters must maintain high performance across multiple storefront languages.", "Vague", "e-commerce", "hw_vag_04", False),
    ("Live classroom breakout audio ought to remain clear with minimal latency for distant learners.", "Vague", "education", "hw_vag_05", False),
    ("Industrial gateway MQTT brokers need to absorb large numbers of concurrent telemetry bursts reliably.", "Vague", "iot", "hw_vag_06", False),
    ("Compliance PDF exports for quarterly audits must render within an acceptable time.", "Vague", "banking", "hw_vag_07", False),
    ("Remote patient monitoring dashboards shall refresh arrhythmia alerts in a timely manner.", "Vague", "healthcare", "hw_vag_08", False),
    ("Warehouse handheld scanners ought to maintain sufficient battery charge across typical shifts.", "Vague", "e-commerce", "hw_vag_09", False),
    ("Autograder workers need adequate CPU headroom to evaluate several hundred concurrent notebooks.", "Vague", "education", "hw_vag_10", False),
    ("Smart-grid phase monitors must transmit frequency anomalies rapidly to regional control rooms.", "Vague", "iot", "hw_vag_11", False),
    ("Distributed cache invalidations should propagate quickly across edge points of presence.", "Vague", "enterprise_it", "hw_vag_12", False),
    # 8 keyword-light Vague examples (avoiding quickly/fast/efficiently/multiple/high performance/acceptable/timely/adequate/sufficient/minimal/large number)
    ("Search indexing overhead must stay modest during nightly bulk imports.", "Vague", "enterprise_it", "hw_vag_kl_01", True),
    ("The telemetry broker shall sustain healthy throughput across concurrent device bursts.", "Vague", "iot", "hw_vag_kl_02", True),
    ("Database failover needs to wrap up shortly after primary node loss.", "Vague", "banking", "hw_vag_kl_03", True),
    ("Memory footprint during batch scoring should remain lean on edge gateways.", "Vague", "iot", "hw_vag_kl_04", True),
    ("Packet retransmission backoff must escalate gradually under congestion.", "Vague", "enterprise_it", "hw_vag_kl_05", True),
    ("The mobile checkout flow ought to feel snappy on mid-range handsets.", "Vague", "e-commerce", "hw_vag_kl_06", True),
    ("Background sync jobs will consume negligible battery over an overnight cycle.", "Vague", "healthcare", "hw_vag_kl_07", True),
    ("Alert notifications must arrive promptly once an anomaly triggers.", "Vague", "education", "hw_vag_kl_08", True),

    # ==================== HANDWRITTEN: SUBJECTIVE (20: 12 standard + 8 keyword-light) ====================
    ("The developer API documentation portal needs an intuitive layout that engineers find pleasant to explore.", "Subjective", "enterprise_it", "hw_subj_01", False),
    ("Patient discharge summaries printed on ward printers must look professional and reassuring.", "Subjective", "healthcare", "hw_subj_02", False),
    ("Retail wealth mobile screens ought to feel simple and convenient for novice investors.", "Subjective", "banking", "hw_subj_03", False),
    ("Holiday promotional landing pages must appear vibrant and attractive to impulse shoppers.", "Subjective", "e-commerce", "hw_subj_04", False),
    ("Freshman course planners should feature a user-friendly design easy to learn without guidance.", "Subjective", "education", "hw_subj_05", False),
    ("Smart speaker setup flows need to feel effortless and self-explanatory out of the box.", "Subjective", "iot", "hw_subj_06", False),
    ("Admin security audit consoles must present threat graphs in a clean, modern style.", "Subjective", "enterprise_it", "hw_subj_07", False),
    ("Telehealth mobile check-ins ought to carry a warm, friendly tone for anxious patients.", "Subjective", "healthcare", "hw_subj_08", False),
    ("Commercial banking portals shall present multi-currency wires in a neat, naturally understandable hierarchy.", "Subjective", "banking", "hw_subj_09", False),
    ("Marketplace seller analytics should look appealing and fun rather than overly dense.", "Subjective", "e-commerce", "hw_subj_10", False),
    ("Digital graduation diplomas must look dignified and visually impressive when shared online.", "Subjective", "education", "hw_subj_11", False),
    ("Connected dashcam companion apps ought to make video trimming smooth and enjoyable.", "Subjective", "iot", "hw_subj_12", False),
    # 8 keyword-light Subjective examples (avoiding user-friendly/intuitive/attractive/simple/convenient/easy/professional/clean/modern/friendly/pleasant/appealing)
    ("The onboarding wizard shall project a trustworthy, polished brand tone.", "Subjective", "banking", "hw_subj_kl_01", True),
    ("Error dialogs must sound empathetic rather than overly technical to patients.", "Subjective", "healthcare", "hw_subj_kl_02", True),
    ("Dashboard color palettes should harmonize cleanly across dark and light modes.", "Subjective", "enterprise_it", "hw_subj_kl_03", True),
    ("Course authoring screens need an uncluttered layout that instructors enjoy using.", "Subjective", "education", "hw_subj_kl_04", True),
    ("Voice prompts in the smart thermostat must feel natural and non-intrusive.", "Subjective", "iot", "hw_subj_kl_05", True),
    ("PDF invoices generated for enterprise buyers ought to look executive-ready.", "Subjective", "e-commerce", "hw_subj_kl_06", True),
    ("Navigation breadcrumbs should follow common-sense mental models for new clerks.", "Subjective", "enterprise_it", "hw_subj_kl_07", True),
    ("Visual transitions between chart filters must appear refined and tasteful.", "Subjective", "e-commerce", "hw_subj_kl_08", True),

    # ==================== HANDWRITTEN: INCOMPLETE (20: 12 standard + 8 keyword-light) ====================
    ("Microservice circuit breakers shall shed non-critical traffic if necessary during regional outages.", "Incomplete", "enterprise_it", "hw_inc_01", False),
    ("Clinical genetic counselors may export raw variant files when required by external tumor boards.", "Incomplete", "healthcare", "hw_inc_02", False),
    ("High-risk forex settlements must trigger secondary compliance holds under suitable conditions.", "Incomplete", "banking", "hw_inc_03", False),
    ("Storefront catalog feeds shall capture clothing attributes including SKU, fabric, sizing, care notes, etc.", "Incomplete", "e-commerce", "hw_inc_04", False),
    ("Exact storage retention rules for proctoring video archives remain TBD pending legal review.", "Incomplete", "education", "hw_inc_05", False),
    ("Autonomous warehouse robots shall yield right-of-way or pause operations as appropriate near human staff.", "Incomplete", "iot", "hw_inc_06", False),
    ("Webhook delivery endpoints must downgrade TLS ciphers only where possible for legacy banking partners.", "Incomplete", "banking", "hw_inc_07", False),
    ("Hospital disaster mode shall disable non-core telemetry streams as needed to protect ICU bandwidth.", "Incomplete", "healthcare", "hw_inc_08", False),
    ("Marketplace loyalty points will expire or convert to store credit depending on account standing.", "Incomplete", "e-commerce", "hw_inc_09", False),
    ("Instructors may override autograder test weights in the [course policy] configuration tab.", "Incomplete", "education", "hw_inc_10", False),
    ("Edge gateways shall purge stale local diagnostic dumps, temporary logs, core snapshots, and so on.", "Incomplete", "iot", "hw_inc_11", False),
    ("Enterprise SSO login flows must enforce adaptive step-up challenges under suspicious circumstances.", "Incomplete", "enterprise_it", "hw_inc_12", False),
    # 8 keyword-light Incomplete examples (avoiding if necessary/when required/under suitable/as appropriate/as needed/where possible/tbd/etc./and so on)
    ("The payment service shall retry failed settlements until the gateway stabilizes.", "Incomplete", "banking", "hw_inc_kl_01", True),
    ("Access tokens for external partners shall expire after an organization-specific grace period.", "Incomplete", "enterprise_it", "hw_inc_kl_02", True),
    ("Sensor readings falling outside normal operating bounds must be quarantined.", "Incomplete", "iot", "hw_inc_kl_03", True),
    ("The system shall escalate unresolved support tickets to senior staff.", "Incomplete", "e-commerce", "hw_inc_kl_04", True),
    ("Offline mobile edits will be reconciled upon reconnection.", "Incomplete", "healthcare", "hw_inc_kl_05", True),
    ("The payroll module must withhold regional taxes for eligible contractors.", "Incomplete", "banking", "hw_inc_kl_06", True),
    ("Audit records shall be archived to cold storage prior to permanent purging.", "Incomplete", "enterprise_it", "hw_inc_kl_07", True),
    ("Firmware updates can be deferred by fleet operators.", "Incomplete", "iot", "hw_inc_kl_08", True),
]


def _normalize_for_dedup(text: str) -> str:
    """Lowercase and strip punctuation/whitespace for exact duplicate checks."""
    text = text.lower().strip()
    text = re.sub(r"[^\w\s]", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def _load_public_sources() -> tuple[pd.DataFrame, dict[str, list[str]]]:
    """Load raw PROMISE CSV and PURE XML text_body entries."""
    promise_path = config.RAW_DATA_DIR / "PROMISE-relabeled-NICE.csv"
    pure_zip_path = config.RAW_DATA_DIR / "PURE-requirements-xml.zip"

    if not promise_path.exists() or not pure_zip_path.exists():
        raise FileNotFoundError(
            "Raw public datasets not found in data/raw/. Expected "
            f"{promise_path} and {pure_zip_path}."
        )

    promise_df = pd.read_csv(promise_path)
    promise_df["clean_text"] = (
        promise_df["RequirementText"]
        .astype(str)
        .str.strip()
        .str.strip("'")
        .str.strip('"')
        .str.replace(r"\s+", " ", regex=True)
        .str.strip()
    )

    pure_docs: dict[str, list[str]] = {}
    with zipfile.ZipFile(pure_zip_path) as zf:
        for member in zf.namelist():
            if not member.endswith(".xml") or member.startswith("__MACOSX"):
                continue
            doc_name = member.split("/")[-1]
            root = ET.fromstring(zf.read(member))
            entries = []
            for el in root.iter():
                if el.tag.endswith("text_body"):
                    txt = " ".join("".join(el.itertext()).split())
                    if txt:
                        entries.append(txt)
            pure_docs[doc_name] = entries

    return promise_df, pure_docs


def _extract_public_rows() -> list[dict]:
    """Resolve every curated public entry verbatim from raw PROMISE / PURE files."""
    promise_df, pure_docs = _load_public_sources()
    rows: list[dict] = []

    for dataset_type, identifier, label, domain, pattern_group in CURATED_PUBLIC:
        if dataset_type == "promise":
            row_idx = int(identifier)
            text = str(promise_df.loc[row_idx, "clean_text"])
            origin = f"PROMISE_NFR:row_{row_idx}"
        elif dataset_type == "pure":
            doc_name, expected_text = identifier  # type: ignore[misc]
            candidates = pure_docs.get(doc_name, [])
            if expected_text not in candidates:
                raise ValueError(
                    f"Exact PURE text not found in {doc_name}: {expected_text!r}"
                )
            text = expected_text
            origin = f"PURE:{doc_name}"
        else:
            raise ValueError(f"Unknown public dataset_type: {dataset_type}")

        rows.append(
            {
                "text": text,
                "label": label,
                "source": "public",
                "domain": domain,
                "pattern_group": pattern_group,
                "origin_ref": origin,
            }
        )

    return rows


def _deduplicate_within(df: pd.DataFrame, threshold: int) -> tuple[pd.DataFrame, int, int]:
    """Remove exact and near-duplicate rows within a DataFrame."""
    exact_removed = 0
    near_removed = 0
    kept_indices: list[int] = []
    kept_norms: list[str] = []
    seen_exact: set[str] = set()

    for idx, row in df.iterrows():
        norm = _normalize_for_dedup(str(row["text"]))
        if norm in seen_exact:
            exact_removed += 1
            continue

        is_near = False
        for prev_norm in kept_norms:
            if fuzz.token_sort_ratio(norm, prev_norm) >= threshold:
                is_near = True
                break
        if is_near:
            near_removed += 1
            continue

        seen_exact.add(norm)
        kept_norms.append(norm)
        kept_indices.append(idx)

    return df.loc[kept_indices].reset_index(drop=True), exact_removed, near_removed


def _check_cross_split_leakage(
    main_df: pd.DataFrame,
    handwritten_df: pd.DataFrame,
    threshold: int,
) -> list[tuple[str, str, float]]:
    """Return any pairs across main_df and handwritten_df exceeding similarity threshold."""
    main_norms = [_normalize_for_dedup(t) for t in main_df["text"]]
    hw_norms = [_normalize_for_dedup(t) for t in handwritten_df["text"]]
    violations: list[tuple[str, str, float]] = []

    for i, h_norm in enumerate(hw_norms):
        for j, m_norm in enumerate(main_norms):
            score = fuzz.token_sort_ratio(h_norm, m_norm)
            if score >= threshold:
                violations.append(
                    (
                        str(handwritten_df.loc[i, "text"]),
                        str(main_df.loc[j, "text"]),
                        float(score),
                    )
                )
    return violations


def build_datasets() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Construct, validate, deduplicate, and save main and handwritten datasets."""
    public_rows = _extract_public_rows()
    synthetic_rows = [
        {
            "text": text,
            "label": label,
            "source": "synthetic",
            "domain": domain,
            # Group across domains whenever the underlying pattern/cue suffix matches
            # so identical cue templates never leak across train and test splits.
            "pattern_group": "syn_pat_" + re.sub(r"^syn_[a-z]+_", "", pattern_group),
            "origin_ref": "authored_synthetic",
        }
        for text, label, domain, pattern_group in SYNTHETIC_REQUIREMENTS
    ]

    main_df = pd.DataFrame(public_rows + synthetic_rows)
    main_df, exact_rm, near_rm = _deduplicate_within(
        main_df, threshold=config.NEAR_DUPLICATE_THRESHOLD
    )
    print(
        f"[main_df] Before dedup: {len(public_rows) + len(synthetic_rows)} | "
        f"Exact removed: {exact_rm} | Near-dup removed (>={config.NEAR_DUPLICATE_THRESHOLD}): {near_rm} | "
        f"Remaining: {len(main_df)}"
    )

    hw_df = pd.DataFrame(
        [
            {
                "text": text,
                "label": label,
                "source": "handwritten",
                "domain": domain,
                "pattern_group": pattern_group,
                "avoids_obvious_keywords": avoids_kw,
            }
            for text, label, domain, pattern_group, avoids_kw in HANDWRITTEN_TEST_SET
        ]
    )
    hw_df, hw_exact_rm, hw_near_rm = _deduplicate_within(
        hw_df, threshold=config.NEAR_DUPLICATE_THRESHOLD
    )
    print(
        f"[handwritten_df] Exact removed: {hw_exact_rm} | "
        f"Near-dup removed: {hw_near_rm} | Remaining: {len(hw_df)}"
    )

    # Check cross-split leakage between main dataset and handwritten test set
    violations = _check_cross_split_leakage(
        main_df, hw_df, threshold=config.CROSS_SPLIT_SIMILARITY_THRESHOLD
    )
    if violations:
        print(f"WARNING: Found {len(violations)} cross-split high-similarity pairs:")
        for hw_txt, m_txt, score in violations[:10]:
            print(f"  score={score:.1f} | HW={hw_txt!r} | MAIN={m_txt!r}")
        raise RuntimeError(
            "Cross-split similarity violation detected between main dataset and handwritten test set."
        )

    # Assign stable deterministic IDs
    main_df.insert(0, "id", [f"REQ-{i + 1:04d}" for i in range(len(main_df))])
    hw_df.insert(0, "id", [f"HW-{i + 1:04d}" for i in range(len(hw_df))])

    # Save to CSV
    main_df.to_csv(config.DATASET_PATH, index=False, encoding="utf-8")
    hw_df.to_csv(config.HANDWRITTEN_TEST_PATH, index=False, encoding="utf-8")

    print("\n=== MAIN DATASET SUMMARY ===")
    print("Total rows:", len(main_df))
    print("Label counts:\n", main_df["label"].value_counts().to_dict())
    print("Source counts:\n", main_df["source"].value_counts().to_dict())
    print("Label x Source:\n", pd.crosstab(main_df["label"], main_df["source"]))
    print("Unique pattern_groups:", main_df["pattern_group"].nunique())

    print("\n=== HANDWRITTEN TEST SET SUMMARY ===")
    print("Total rows:", len(hw_df))
    print("Label counts:\n", hw_df["label"].value_counts().to_dict())
    print(
        "Avoids obvious keywords:\n",
        pd.crosstab(hw_df["label"], hw_df["avoids_obvious_keywords"]),
    )

    return main_df, hw_df


if __name__ == "__main__":
    build_datasets()
