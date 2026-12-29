"""Offline tests: the LLM is replaced by a scripted LangChain Runnable, so no Ollama / network is needed.
Run from the Codebase folder:  python -m unittest discover -s tests -v"""
import json
import os
import sys
import tempfile
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from langchain_core.runnables import RunnableLambda

import extract, jd as jdmod, loaders, main as cli, render, revise, tailor, verify
from ats import ats_report
from ground import ungrounded_numbers
from llm import LLMFormatError, run_json

HERE = os.path.dirname(__file__)
RESUME = open(os.path.join(HERE, "..", "sample", "resume_asha.txt"), encoding="utf-8").read()
JDTEXT = open(os.path.join(HERE, "..", "sample", "job_description.txt"), encoding="utf-8").read()


def scripted(overrides=None, calls=None):
    """Fake chat model: picks a canned JSON reply from the JSON-shape line in the prompt."""
    overrides = overrides or {}
    replies = {
        '"name": "<full name>"': {"name": "Asha Verma", "location": "Bengaluru, India"},
        '"education": [': {"education": [{"degree": "B.Tech in Computer Science", "institution": "Visvesvaraya Technological University", "dates": "2015 - 2019", "details": ""}]},
        '"experience": [{"title"': {"experience": [
            {"title": "Senior Software Engineer", "company": "Northwind Retail", "dates": "Jan 2022 - Present", "bullets": [
                "Built Java and Spring Boot microservices that process 2 million orders per day",
                "Reduced API latency by 35% by adding Redis caching and tuning SQL queries",
                "Mentored 3 junior engineers and led weekly code reviews"]},
            {"title": "Software Engineer", "company": "Contoso Labs", "dates": "Jul 2019 - Dec 2021", "bullets": [
                "Developed REST APIs in Python and Flask for an inventory platform",
                "Migrated a monolith to Docker containers on AWS, cutting deployment time from 2 hours to 20 minutes",
                "Wrote unit tests with PyTest, raising coverage to 85%"]},
            {"title": "CTO", "company": "Initech", "dates": "2010", "bullets": ["Invented everything"]}]},   # hallucinated job
        '"skills": ["<skill>"]': {"skills": ["Java", "Spring Boot", "Python", "Flask", "SQL", "PostgreSQL", "Redis", "Docker", "AWS", "Git", "REST APIs", "Rust"]},  # Rust hallucinated
        '"achievements": ["<achievement>"]': {"achievements": ["AWS Certified Developer - Associate (2021)", "Winner, Northwind internal hackathon 2023"]},
        '"projects": [{"name"': {"projects": [{"name": "Order Tracker", "description": "Kafka-based tool that streams order status updates to a dashboard"}]},
        '"required_skills"': {"title": "Backend Engineer", "company": "Fabrikam Commerce",
                              "required_skills": ["Java", "Spring Boot", "SQL", "PostgreSQL", "Kafka", "Docker", "Kubernetes", "AWS", "REST APIs", "microservices", "GraphQL"],
                              "preferred_skills": ["Redis", "Jenkins", "CI/CD"], "responsibilities": ["Design and build scalable microservices"],
                              "keywords": ["order processing"]},
        '"evidenced"': {"evidenced": ["Java", "Kubernetes"], "gaps": ["Kafka"]},     # Kubernetes is NOT in the CV -> must be rejected
        '{"summary": ""}': {"summary": "Backend engineer with 5 years of experience building Java and Spring Boot microservices, Redis caching and PostgreSQL-backed REST APIs."},
        '{"bullet": "<rewritten bullet>"}': None,   # echoes the original bullet with a verb-first tweak
        '{"text": ""}': {"text": "Backend engineer focused on Java, Spring Boot and Kafka."},
    }
    replies.update(overrides)

    def fn(pv):
        text = pv.to_string()
        if calls is not None:
            calls.append(text)
        for marker, reply in replies.items():
            if marker in text:
                if reply is None:   # bullet: echo the original bullet
                    reply = {"bullet": text.split("ORIGINAL BULLET:")[1].split("Rewrite it.")[0].strip()}
                return reply if isinstance(reply, str) else json.dumps(reply)
        return "{}"
    return RunnableLambda(fn)


class Pipeline(unittest.TestCase):
    """End-to-end pipeline with a fake model: extraction, JD parsing, tailoring and ATS scoring without Ollama."""
    def test_extract_drops_hallucinations_and_keeps_regex_contact(self):
        cv = extract.extract_resume(RESUME, scripted(), use_structure=False)
        self.assertEqual(cv["name"], "Asha Verma")
        self.assertEqual(cv["contact"]["email"], "asha.verma@example.com")
        self.assertTrue(cv["contact"]["phone"].startswith("+91"))
        self.assertIn("github.com/ashaverma", cv["contact"]["links"])
        self.assertEqual([j["company"] for j in cv["experience"]], ["Northwind Retail", "Contoso Labs"])  # Initech dropped
        self.assertNotIn("Rust", cv["skills"])
        self.assertEqual(len(cv["education"]), 1)

    def test_json_retry_then_success_and_failure(self):
        state = {"n": 0}

        def flaky(pv):
            state["n"] += 1
            return "not json at all" if state["n"] == 1 else '{"ok": 1}'
        out = run_json(RunnableLambda(flaky), "sys", "hi {x}{hint}", {"x": "y"})
        self.assertEqual(out, {"ok": 1})
        self.assertEqual(state["n"], 2)
        with self.assertRaises(LLMFormatError):
            run_json(RunnableLambda(lambda pv: "garbage"), "sys", "hi{hint}", {}, retries=1)

    def test_bullet_mistaken_for_job_is_rejected_and_bullets_recovered(self):
        bad = {"experience": [
            {"title": "Senior Software Engineer", "company": "Northwind Retail", "dates": "Jan 2022 - Present",
             "bullets": ["Mentored 3 junior engineers and led weekly code reviews"]},      # model dropped 2 of 3 bullets
            {"title": "Software Engineer", "company": "Contoso Labs", "dates": "Jul 2019 - Dec 2021", "bullets": []},
            {"title": "Wrote unit tests with PyTest, raising coverage to 85%", "company": "Contoso Labs", "dates": "", "bullets": []}]}
        cv = extract.extract_resume(RESUME, scripted({'"experience": [{"title"': bad}), use_structure=False)
        self.assertEqual([j["title"] for j in cv["experience"]], ["Senior Software Engineer", "Software Engineer"])
        self.assertEqual(len(cv["experience"][0]["bullets"]), 3)
        self.assertEqual(len(cv["experience"][1]["bullets"]), 3)

    def test_duplicate_job_merged_and_degree_not_a_job(self):
        j = {"title": "Software Engineer", "company": "Contoso Labs", "dates": "Jul 2019 - Dec 2021"}
        data = {"experience": [
            {"title": "Senior Software Engineer", "company": "Northwind Retail", "dates": "Jan 2022 - Present", "bullets": []},
            dict(j, bullets=["Developed REST APIs in Python and Flask for an inventory platform"]),
            dict(j, bullets=[]),
            {"title": "B.Tech in Computer Science", "company": "Visvesvaraya Technological University", "dates": "2015 - 2019", "bullets": []}]}
        cv = extract.extract_resume(RESUME, scripted({'"experience": [{"title"': data}), use_structure=False)
        self.assertEqual([x["company"] for x in cv["experience"]], ["Northwind Retail", "Contoso Labs"])
        self.assertEqual(len(cv["experience"][1]["bullets"]), 3)   # recovered from the source

    def test_looping_or_invented_bullets_filtered_and_section_header_not_a_job(self):
        loop = ["Configured and maintained a Kafka cluster for reliable message delivery."] * 40
        data = {"experience": [
            {"title": "Senior Software Engineer", "company": "Northwind Retail", "dates": "Jan 2022 - Present",
             "bullets": ["Built Java and Spring Boot microservices that process 2 million orders per day"] + loop},
            {"title": "PROJECTS", "company": "", "dates": "", "bullets": loop}]}
        cv = extract.extract_resume(RESUME, scripted({'"experience": [{"title"': data}), use_structure=False)
        self.assertEqual([j["title"] for j in cv["experience"]], ["Senior Software Engineer"])
        self.assertEqual(len(cv["experience"][0]["bullets"]), 3)    # looping lines dropped; real bullets recovered from the source

    def test_education_duplicates_merged_and_empty_section_retried(self):
        dup = {"education": [
            {"degree": "B.Tech in Computer Science", "institution": "Visvesvaraya Technological University", "dates": "2015 - 2019", "details": "2015 - 2019"},
            {"degree": "", "institution": "Visvesvaraya", "dates": "", "details": ""}]}
        cv = extract.extract_resume(RESUME, scripted({'"education": [': dup}), use_structure=False)
        self.assertEqual(len(cv["education"]), 1)
        self.assertEqual(cv["education"][0]["details"], "")
        seq = iter([{"education": []}, dup])           # first answer empty -> one retry
        replies = {'"education": [': None}
        llm = scripted()
        base = llm.invoke

        def fn(pv):
            t = pv.to_string()
            if '"education": [' in t and "RESUME TEXT" in t:
                return json.dumps(next(seq))
            return base(pv).content if hasattr(base(pv), "content") else base(pv)
        cv2 = extract.extract_resume(RESUME, RunnableLambda(fn), use_structure=False)
        self.assertEqual(len(cv2["education"]), 1)

    def test_title_only_keywords_dropped(self):
        header_kw = {"required_skills": ["Java", "Backend"], "preferred_skills": ["Order Platform"],
                     "keywords": [], "title": "Backend Engineer", "company": "", "responsibilities": []}
        jd = jdmod.parse_job_description(JDTEXT, scripted({'"required_skills"': header_kw}))
        self.assertIn("Java", jd["required_skills"])
        self.assertNotIn("Backend", jd["required_skills"])
        self.assertNotIn("Order Platform", jd["preferred_skills"])

    def test_summary_listing_employers_is_replaced(self):
        llm = scripted({'{"summary": ""}': {"summary": "Worked at Northwind Retail then Contoso Labs."}})
        cv = extract.extract_resume(RESUME, llm, use_structure=False)
        jd = jdmod.parse_job_description(JDTEXT, llm)
        out, _ = tailor.tailor(cv, jd, llm, RESUME)
        self.assertNotIn("Northwind", out["summary"])
        self.assertTrue(any("lists employers" in w for w in out["_warnings"]))

    def test_failed_extraction_call_does_not_abort(self):
        cv = extract.extract_resume(RESUME, scripted({'"skills": ["<skill>"]': "garbage"}), use_structure=False)
        self.assertEqual(cv["skills"], [])
        self.assertTrue(any(w.startswith("skills") for w in cv["_warnings"]))
        self.assertTrue(cv["experience"])

    def test_jd_keywords_are_grounded_in_posting(self):
        jd = jdmod.parse_job_description(JDTEXT, scripted())
        self.assertNotIn("GraphQL", jd["required_skills"])         # not in the posting -> dropped
        self.assertIn("Kafka", jd["required_skills"])
        self.assertIn("Redis", jd["preferred_skills"])

    def test_jd_regex_fallback_when_model_fails(self):
        jd = jdmod.parse_job_description(JDTEXT, RunnableLambda(lambda pv: "garbage"))
        self.assertTrue(jd["keywords"])
        self.assertTrue(any("regex fallback" in w for w in jd["_warnings"]))

    def test_review_rejects_unsupported_keyword(self):
        llm = scripted()
        cv = extract.extract_resume(RESUME, llm, use_structure=False)
        jd = jdmod.parse_job_description(JDTEXT, llm)
        rev = tailor.review(cv, jd, llm)
        self.assertNotIn("Kubernetes", rev["evidenced"])
        self.assertIn("Java", rev["evidenced"])
        self.assertIn("Kubernetes", rev["gaps"])

    def test_tailor_keeps_truthful_rewrite_and_reverts_invented_numbers(self):
        llm = scripted()
        cv = extract.extract_resume(RESUME, llm, use_structure=False)
        jd = jdmod.parse_job_description(JDTEXT, llm)
        out, _ = tailor.tailor(cv, jd, llm, RESUME)
        self.assertIn("Redis caching", out["summary"])
        self.assertEqual(out["experience"][0]["bullets"], cv["experience"][0]["bullets"])
        # now a model that invents a metric: the original bullets must be kept
        bad = scripted({'{"bullet": "<rewritten bullet>"}': {"bullet": "Cut latency by 99%"},
                        '{"summary": ""}': {"summary": "Delivered 500% growth."}})
        out2, _ = tailor.tailor(cv, jd, bad, RESUME)
        self.assertEqual(out2["experience"][0]["bullets"], cv["experience"][0]["bullets"])
        self.assertNotIn("500%", out2["summary"])
        self.assertTrue(out2["summary"].startswith("Senior Software Engineer with hands-on experience in"))   # template fallback
        self.assertTrue(any("invented numbers" in w for w in out2["_warnings"]))

    def test_rewrite_that_drops_a_number_is_rejected(self):
        llm = scripted()
        cv = extract.extract_resume(RESUME, llm, use_structure=False)
        jd = jdmod.parse_job_description(JDTEXT, llm)
        drop = scripted({'{"bullet": "<rewritten bullet>"}': {"bullet": "Improved API latency with caching"}})
        out, _ = tailor.tailor(cv, jd, drop, RESUME)
        self.assertIn("Reduced API latency by 35% by adding Redis caching and tuning SQL queries", out["experience"][0]["bullets"])
        self.assertTrue(any("dropped or altered the number" in w for w in out["_warnings"]))

    def test_rewrite_adding_a_skill_from_another_job_is_rejected(self):
        llm = scripted()
        cv = extract.extract_resume(RESUME, llm, use_structure=False)
        jd = jdmod.parse_job_description(JDTEXT, llm)
        stuff = scripted({'{"bullet": "<rewritten bullet>"}': {"bullet": "Developed REST APIs in Python and Flask with Java and Spring Boot for an inventory platform"}})
        out, _ = tailor.tailor(cv, jd, stuff, RESUME)
        self.assertTrue(any("added unsupported terms" in w for w in out["_warnings"]))
        self.assertNotIn("Java and Spring Boot for an inventory", " ".join(out["experience"][1]["bullets"]))

    def test_skills_reordered_by_relevance(self):
        llm = scripted()
        cv = extract.extract_resume(RESUME, llm, use_structure=False)
        jd = jdmod.parse_job_description(JDTEXT, llm)
        out, _ = tailor.tailor(cv, jd, llm, RESUME)
        self.assertNotIn(out["skills"][0], ("Git", "Flask", "Python"))

    def test_ats_report_scores_and_flags_missing(self):
        llm = scripted()
        cv = extract.extract_resume(RESUME, llm, use_structure=False)
        jd = jdmod.parse_job_description(JDTEXT, llm)
        rep = ats_report(cv, jd)
        self.assertIn("Kafka", rep["matched"])        # appears in the project description
        self.assertIn("Kubernetes", rep["missing"])
        self.assertTrue(0 < rep["overall"] < 100)
        cv["skills"].append("Kubernetes")
        self.assertGreater(ats_report(cv, jd)["keyword_score"], rep["keyword_score"])

    def test_ground_helpers(self):
        self.assertEqual(ungrounded_numbers("cut 35% and 99%", "reduced by 35%"), ["99%"])


class TwoModels(unittest.TestCase):
    """Model A (drafter) and model B (reviewer) are separate Runnables."""

    def _setup(self):
        a = scripted()
        cv = extract.extract_resume(RESUME, a, use_structure=False)
        jd = jdmod.parse_job_description(JDTEXT, a)
        return a, cv, jd

    def test_judge_verdicts(self):
        yes = RunnableLambda(lambda pv: '{"adds_new_facts": "yes", "offending_words": ["kafka"], "reason": "adds Kafka"}')
        no = RunnableLambda(lambda pv: '{"adds_new_facts": "no", "offending_words": [], "reason": "rephrase"}')
        junk = RunnableLambda(lambda pv: "garbage")
        orig, new = "Built APIs for orders", "Developed Kafka APIs for orders"
        ok, why = verify.judge(yes, orig, new, source="Built APIs for orders")
        self.assertFalse(ok)
        self.assertIn("kafka", why)
        self.assertTrue(verify.judge(no, orig, new)[0])
        self.assertEqual(verify.judge(junk, orig, new), (True, "reviewer unavailable"))        # fails open
        self.assertEqual(verify.judge(RunnableLambda(lambda pv: '{"x": 1}'), orig, new)[1], "reviewer unavailable")

    def test_judge_checks_the_reviewers_claim_against_the_cv(self):
        calls = []

        def fn(pv):
            calls.append(1)
            return '{"adds_new_facts": "yes", "offending_words": ["kafka"], "reason": "new tool"}'
        yes = RunnableLambda(fn)
        # 'Kafka' is in the candidate's own CV -> the reviewer's complaint is not a fabrication
        ok, why = verify.judge(yes, "Built APIs for orders", "Developed Kafka APIs for orders", source="I built Kafka consumers")
        self.assertTrue(ok)
        self.assertIn("in the CV", why)
        # nothing new to check -> reviewer is not even called
        self.assertEqual(verify.judge(yes, "Built APIs for orders", "Built the APIs for orders", source="")[1], "no new words")
        self.assertEqual(len(calls), 1)
        self.assertEqual(verify.new_words("Designed APIs", "Designing APIs with robust caching"), ["robust", "caching"])

    def test_reviewer_rejection_keeps_original_text(self):
        a, cv, jd = self._setup()
        # model A rewrites every bullet cosmetically; model B says they add facts
        a = scripted({'{"bullet": "<rewritten bullet>"}': {"bullet": "Built Java and Spring Boot microservices that process 2 million orders per day, improving things"}})
        b = RunnableLambda(lambda pv: '{"adds_new_facts": "yes", "offending_words": ["improving"], "reason": "extra claim"}' if "ORIGINAL:" in pv.to_string() else "{}")
        out, _ = tailor.tailor(cv, jd, a, RESUME, b)
        self.assertEqual(out["experience"][0]["bullets"], cv["experience"][0]["bullets"])
        self.assertGreater(out["_reviewer_stats"]["rejected"], 0)
        self.assertTrue(any("reviewer rejected" in w for w in out["_warnings"]))

    def test_reviewer_approval_accepts_rewrite_and_counts_calls(self):
        a, cv, jd = self._setup()
        a = scripted({'{"bullet": "<rewritten bullet>"}': {"bullet": "Mentored 3 junior engineers and led weekly code reviews effectively"}})
        calls = []

        def judge_fn(pv):
            t = pv.to_string()
            if "ORIGINAL:" in t:
                calls.append(1)
                return '{"adds_new_facts": "no", "reason": "same"}'
            return json.dumps({"evidenced": ["Java"], "gaps": []})
        out, _ = tailor.tailor(cv, jd, a, RESUME, RunnableLambda(judge_fn))
        self.assertEqual(out["_reviewer_stats"]["rejected"], 0)
        self.assertEqual(out["_reviewer_stats"]["judged"], len(calls))
        self.assertGreaterEqual(len(calls), 1)

    def test_rejection_reason_is_fed_back_to_model_a_for_one_retry(self):
        a, cv, jd = self._setup()
        base = scripted()
        prompts_seen = []

        def a_fn(pv):
            t = pv.to_string()
            if "ORIGINAL BULLET:" in t:
                prompts_seen.append(t)
                old = t.split("ORIGINAL BULLET:")[1].split("Rewrite it.")[0].strip().splitlines()[0]
                if "previous rewrite was rejected" in t:
                    return json.dumps({"bullet": old})                       # second attempt: faithful
                return json.dumps({"bullet": old + " with robust elegant design"})   # first attempt: fluff
            r = base.invoke(pv)
            return r.content if hasattr(r, "content") else r

        def b_fn(pv):
            t = pv.to_string()
            if "ORIGINAL:" in t:
                return '{"adds_new_facts": "%s", "offending_words": ["robust"], "reason": "adds fluff"}' % ("yes" if "robust" in t else "no")
            return json.dumps({"evidenced": ["Java"], "gaps": []})
        out, _ = tailor.tailor(cv, jd, RunnableLambda(a_fn), RESUME, RunnableLambda(b_fn))
        st = out["_reviewer_stats"]
        self.assertGreater(st["retries"], 0)
        self.assertGreaterEqual(st["accepted"], 6)
        self.assertTrue(any("previous rewrite was rejected: reviewer rejected (adds" in p for p in prompts_seen))

    def test_review_stage_uses_model_b(self):
        a, cv, jd = self._setup()
        seen = {"a": 0, "b": 0}
        a_fn, b_fn = a.invoke, None

        def a_wrap(pv):
            if '"evidenced"' in pv.to_string():
                seen["a"] += 1
            return a_fn(pv).content if hasattr(a_fn(pv), "content") else a_fn(pv)

        def b_wrap(pv):
            t = pv.to_string()
            if '"evidenced"' in t:
                seen["b"] += 1
                return json.dumps({"evidenced": ["Java"], "gaps": []})
            return '{"adds_new_facts": "no", "reason": ""}'
        tailor.tailor(cv, jd, RunnableLambda(a_wrap), RESUME, RunnableLambda(b_wrap))
        self.assertEqual((seen["a"], seen["b"]), (0, 1))


class Guards(unittest.TestCase):
    """Typical small-model failures: each of these rewrites kept the numbers but changed the claim."""

    def ok(self, new, old):
        return tailor._bullet_ok(new, old, old, [], old, frozenset())

    def test_number_relation_cannot_flip(self):
        old = "Trained 3 new hires, cutting onboarding time by 10%."
        self.assertIn("number refers to", self.ok("Coached 3 new hires, reducing onboarding time to 10%.", old))
        self.assertNotIn("number refers to", self.ok("Coached 3 new hires, reducing onboarding time by 10%.", old))

    def test_number_keeps_the_thing_it_counts(self):
        old = "Built a service that routes orders; automated the busiest queue (~40% of orders), cutting time."
        bad = "Built a service that routes orders, automating ~40% of the busiest queue and cutting time."
        self.assertIn("number refers to", self.ok(bad, old))
        good = "Built a service that routes orders; automated the busiest queue (~40% of orders), cutting time."
        self.assertEqual(self.ok(good, old), "")

    def test_named_terms_cannot_vanish(self):
        old = "Defined CI/CD standards and built Python release automation, reducing toil by 25%."
        self.assertIn("CI/CD", self.ok("Developed Python release automation, reducing toil by 25%.", old))

    def test_cannot_upgrade_the_role(self):
        old = "Developed batch data pipelines with Apache Spark, processing large datasets on AWS."
        new = "Designed and implemented batch data pipelines using Apache Spark, processing large datasets on AWS."
        self.assertIn("stronger role", self.ok(new, old))

    def test_wording_budget(self):
        old = "Automated alert setup in Python ahead of the annual sale."
        new = "Developed scripts utilizing Python for alerting, ensuring consistent checks prior to the annual sale."
        self.assertIn("too much new wording", self.ok(new, old))

    def test_compound_keyword_counts_any_part(self):
        cv = {"summary": "Built Grafana dashboards in Python.", "skills": ["Linux"]}
        jd = {"required_skills": ["Scripting (Python/Go)", "Network Monitoring Tools (Prometheus, Grafana)", "BGP"]}
        rep = ats_report(cv, jd)
        self.assertEqual(rep["missing"], ["BGP"])


class AnyResumeLayout(unittest.TestCase):
    """The layout parser must cope with resumes from any field, not only software roles (fictional examples in sample/examples)."""
    EX = os.path.join(HERE, "..", "sample", "examples")

    def parse(self, name):
        import structure
        return structure.parse(open(os.path.join(self.EX, name), encoding="utf-8").read())

    def test_marketing_pipes_numeric_dates_and_extra_sections(self):
        st = self.parse("resume_marketing.txt")
        self.assertEqual([j["dates"] for j in st["experience"]], ["Jan 2019 \u2013 Present", "03/2016 \u2013 12/2018"])
        self.assertEqual([len(j["bullets"]) for j in st["experience"]], [4, 3])
        self.assertEqual([g["name"] for g in st["skill_groups"]], ["SEO & SEM", "Analytics", "Content & Social"])
        self.assertEqual([e["heading"] for e in st["extra_sections"]], ["Languages", "Volunteer Experience"])   # nothing is dropped
        import structure
        self.assertEqual(structure.split_title_company(st["experience"][0]["left"]), ("Digital Marketing Manager", "BrightWave Media"))

    def test_nurse_uppercase_name_is_not_a_section(self):
        st = self.parse("resume_nurse.txt")
        self.assertEqual(st["preamble"][0], "DANIEL OKAFOR")
        self.assertEqual([e["heading"] for e in st["extra_sections"]], ["Languages"])
        self.assertEqual(st["certifications_heading"], "Licenses & Certifications")
        self.assertEqual(len(st["experience"]), 2)
        self.assertEqual(extract.preamble_identity(st["preamble"]), {"name": "Daniel Okafor", "location": "Austin, TX"})

    def test_fresher_internship_projects_and_pipe_skills(self):
        st = self.parse("resume_fresher.txt")
        self.assertEqual(len(st["experience"]), 1)                       # "INTERNSHIP" counts as experience
        self.assertEqual([p["name"] for p in st["projects"]], ["Retail Sales Forecasting", "Movie Recommender"])
        self.assertEqual(st["skill_groups"][0]["items"], ["Python", "SQL", "Pandas", "Tableau", "Excel", "Git"])
        self.assertEqual(st["experience"][0]["dates"], "Jun 2023 to Aug 2023")

    def test_missing_sections_are_not_invented(self):
        """A resume whose layout parsed cleanly and has no Projects section must not get one from the model."""
        calls = []
        llm = scripted(calls=calls)
        text = open(os.path.join(self.EX, "resume_nurse.txt"), encoding="utf-8").read()
        cv = extract.extract_resume(text, llm)
        self.assertEqual(cv["projects"], [])
        self.assertFalse(any('"projects": [{"name"' in c for c in calls))

    def test_one_line_project_is_kept(self):
        import structure
        st = structure.parse("PROJECTS\nOrder Tracker - a Kafka-based tool that streams order updates\nSKILLS\nPython")
        self.assertEqual(st["projects"][0]["name"], "Order Tracker")
        self.assertIn("Kafka", st["projects"][0]["description"])

    def test_plural_keywords_match(self):
        from ground import has_keyword
        self.assertTrue(has_keyword("Ventilator management", "Ventilators"))
        self.assertTrue(has_keyword("managed ventilators", "Ventilator"))
        self.assertFalse(has_keyword("class action", "Class actions of"))


class KeySkills(unittest.TestCase):
    """The "Key skills for this role" line: only the candidate's own skills, never a skill taken from the job."""
    def test_only_the_candidates_own_skills_in_job_wording(self):
        cv = {"skills": ["Python", "Terraform", "Prometheus", "Java"], "summary": "Built monitoring with Prometheus.",
              "experience": [], "education": [], "projects": []}
        jd = {"required_skills": ["BGP", "Python", "Scripting (Python/Go)"], "keywords": ["Prometheus", "Go", "monitoring"],
              "preferred_skills": [], "responsibilities": ["Monitoring network performance"],
              "_text": "BGP Python Go Prometheus monitoring"}
        top = tailor.key_skills(cv, jd)
        self.assertIn("Python", top)
        self.assertIn("Prometheus", top)
        self.assertNotIn("BGP", top)          # not in the CV: never claimed
        self.assertNotIn("Go", top)           # compound 'Scripting (Python/Go)' contributes only the part that is present
        self.assertNotIn("Java", top)         # in the CV but not asked for by the job


class LostBullets(unittest.TestCase):
    """PDFs that lose their bullet marks: achievements must still be separated, wrapped lines joined."""
    TEXT = ("Jo Lee\njo@example.com\nEXPERIENCE\nProduct Manager - Acme | 2020 - Present\n"
            "Led a team of five to launch the mobile app across three markets and\nregions in one year.\n"
            "Raised retention by 12% through onboarding changes and lifecycle emails sent to\nnew users.\n"
            "Cut churn by 3% with a pricing test that raised Average Order\nValue.\n"
            "EDUCATION\nBSc Maths, State University | 2015 - 2019\n")

    def test_restores_separate_bullets(self):
        import structure
        st = structure.parse(structure.restore_bullets(self.TEXT))
        self.assertEqual(len(st["experience"]), 1)
        b = st["experience"][0]["bullets"]
        self.assertEqual(len(b), 3)
        self.assertTrue(b[0].endswith("regions in one year."))
        self.assertTrue(b[2].endswith("Average Order Value."))

    def test_marked_bullets_untouched(self):
        import structure
        t = "EXPERIENCE\nDev - Acme | 2020 - Present\n- Built a thing.\n- Fixed a thing.\n"
        self.assertEqual(len(structure.parse(structure.restore_bullets(t))["experience"][0]["bullets"]), 2)

    def test_empty_text_is_refused(self):
        with tempfile.TemporaryDirectory() as d:
            p = os.path.join(d, "scan.txt")
            open(p, "w").write("   ")
            self.assertEqual(cli.main(["--resume", p, "--jd", "Analyst. Needs SQL.", "--out", d]), 2)


class OnePage(unittest.TestCase):
    """One-page fit: font shrink first, then least relevant lines dropped; nothing is reworded."""
    def cv(self):
        return {"summary": "A. B. C.", "experience": [
            {"title": "T1", "company": "C1", "bullets": ["python automation one", "two", "three", "four", "five", "network sixth"]},
            {"title": "T2", "company": "C2", "bullets": ["old one", "old two"]}],
            "projects": [{"name": "P", "bullets": ["p1", "p2"]}]}

    def test_drops_least_relevant_never_below_minimum(self):
        from onepage import fit_one_page
        jd = {"_text": "python automation network", "keywords": ["python"]}
        calls = []
        def pages_of(cv, pt=10.0):
            calls.append(1)
            return 2 if sum(len(j["bullets"]) for j in cv["experience"]) > 7 else 1
        out, dropped, _ = fit_one_page(self.cv(), jd, pages_of)
        self.assertEqual(sum(len(j["bullets"]) for j in out["experience"]), 7)
        self.assertTrue(all("old two" in d or "p2" in d or "six" in d or "five" in d for d in dropped), dropped)
        self.assertEqual(out["experience"][0]["bullets"][0], "python automation one")

    def test_font_shrinks_before_any_bullet_is_dropped(self):
        from onepage import fit_one_page
        out, dropped, pt = fit_one_page(self.cv(), {}, lambda cv, pt=10.0: 1 if pt <= 9.6 else 2)
        self.assertEqual(dropped, [])
        self.assertEqual(pt, 9.6)
        self.assertEqual(out, self.cv())

    def test_untouched_when_it_already_fits_or_cannot_be_measured(self):
        from onepage import fit_one_page
        for n in (1, 0):
            out, dropped, _ = fit_one_page(self.cv(), {}, lambda cv, pt=10.0: n)
            self.assertEqual(dropped, [])
            self.assertEqual(out, self.cv())

    def test_never_trims_below_floor(self):
        from onepage import fit_one_page
        out, dropped, _ = fit_one_page(self.cv(), {}, lambda cv, pt=10.0: 2)
        self.assertEqual(len(out["experience"][0]["bullets"]), 4)
        self.assertEqual(len(out["experience"][1]["bullets"]), 1)
        self.assertEqual(len(out["projects"][0]["bullets"]), 1)


class LlamaIndexRetrieval(unittest.TestCase):
    """Real LlamaIndex VectorStoreIndex + retriever, with the offline bag-of-words embedding (no Ollama needed)."""
    JD = {"responsibilities": ["Monitor Prometheus and Grafana dashboards", "Automate deployments with Terraform"],
          "required_skills": ["Python scripting"], "preferred_skills": []}
    FACTS = [("Built Grafana dashboards and Prometheus exporters for monitoring.", "Job A"),
             ("Managed the office coffee rota.", "Job A"),
             ("Automated deployments with Terraform and Jenkins.", "Job B"),
             ("Wrote Python scripting tools for the team.", "Job B")]

    def make(self):
        import retrieve
        r, note = retrieve.build("bow", "http://localhost:11434", self.JD)
        self.assertIsNotNone(r, note)
        r.index_facts(self.FACTS)
        return r

    def test_requirement_finds_its_closest_fact(self):
        r = self.make()
        top = {q: hits[0][1] for q, hits in r.evidence.items()}
        self.assertIn("Prometheus", top["Monitor Prometheus and Grafana dashboards"])
        self.assertIn("Terraform", top["Automate deployments with Terraform"])
        self.assertIn("Python", top["Python scripting"])

    def test_irrelevant_fact_scores_lowest(self):
        r = self.make()
        scores = {t: r.score(t)[0] for t, _ in self.FACTS}
        self.assertEqual(min(scores, key=scores.get), "Managed the office coffee rota.")

    def test_unindexed_text_is_scored_with_the_same_metric(self):
        r = self.make()
        self.assertGreater(r.score("Tuned Prometheus alert rules")[0], r.score("Organised the summer picnic")[0])

    def test_tailor_orders_bullets_by_retrieval_and_changes_no_text(self):
        import retrieve
        cv = {"name": "A B", "contact": {}, "skills": ["Python"], "education": [], "projects": [],
              "experience": [{"title": "SRE", "company": "Acme", "dates": "", "bullets": [
                  "Managed the office coffee rota.", "Built Grafana dashboards and Prometheus exporters for monitoring."]}]}
        r, _ = retrieve.build("bow", "http://localhost:11434", self.JD)
        out, rev = tailor.tailor(cv, dict(self.JD, title="SRE", keywords=[]), scripted(), "", None, r)
        self.assertIn("Prometheus", out["experience"][0]["bullets"][0])
        self.assertIs(rev["_retrieval"], r)

    def test_missing_embedding_model_falls_back(self):
        import retrieve
        r, note = retrieve.build("no-such-embedding-model-xyz", "http://127.0.0.1:9", self.JD)
        self.assertIsNone(r)
        self.assertIn("retrieval off", note)


class Rendering(unittest.TestCase):
    """docx / html / pdf output and the 2-file default."""
    def setUp(self):
        llm = scripted()
        self.cv = extract.extract_resume(RESUME, llm, use_structure=False)
        self.cv["summary"] = "Backend engineer."

    def test_docx_and_markdown_roundtrip(self):
        with tempfile.TemporaryDirectory() as d:
            paths = render.save_all(self.cv, d, "asha")
            txt = loaders.read_document(paths["docx"])
            for needle in ("Asha Verma", "Northwind Retail", "SKILLS", "asha.verma@example.com"):
                self.assertIn(needle, txt)
            self.assertIn("## Experience", open(paths["md"], encoding="utf-8").read())
            self.assertIn("<h2>Education</h2>", open(paths["html"], encoding="utf-8").read())

    @unittest.skipUnless(render.find_chrome(), "Chrome not installed")
    def test_pdf_readable_by_loader(self):
        with tempfile.TemporaryDirectory() as d:
            paths = render.save_all(self.cv, d, "asha")
            self.assertIn("pdf", paths)
            self.assertIn("Northwind Retail", loaders.read_document(paths["pdf"]))

    def test_loader_txt_and_merge(self):
        with tempfile.TemporaryDirectory() as d:
            p = os.path.join(d, "a.txt")
            open(p, "w").write("hello")
            self.assertEqual(loaders.load_sources([p], "world"), "hello\n\nworld")
            with self.assertRaises(ValueError):
                loaders.read_document(os.path.join(d, "a.xyz"))


class Revision(unittest.TestCase):
    """Interactive review commands (edit, undo, save) and their fact checks."""
    def make(self):
        llm = scripted()
        cv = extract.extract_resume(RESUME, llm, use_structure=False)
        jd = jdmod.parse_job_description(JDTEXT, llm)
        self.tmp = tempfile.mkdtemp()
        return revise.Session(cv, jd, llm, RESUME, self.tmp, "asha")

    def test_edit_commands_update_score_live(self):
        s = self.make()
        before = ats_report(s.cv, s.jd)["keyword_score"]
        msg = s.apply("skill add Kubernetes")
        self.assertTrue(msg.startswith("ok. ATS score"))
        self.assertGreater(ats_report(s.cv, s.jd)["keyword_score"], before)
        s.apply("bullet 1 Designed Kafka consumers for order events")
        self.assertIn("Designed Kafka consumers for order events", s.cv["experience"][0]["bullets"])
        s.apply("achievement Speaker at an internal tech talk")
        self.assertIn("Speaker at an internal tech talk", s.cv["achievements"])
        self.assertIn("usage", s.apply("bullet 9 nope"))

    def test_undo(self):
        s = self.make()
        s.apply("skill add Kubernetes")
        self.assertIn("Kubernetes", s.cv["skills"])
        self.assertTrue(s.apply("undo").startswith("undone"))
        self.assertNotIn("Kubernetes", s.cv["skills"])

    def test_refine_accepted_and_rejected(self):
        s = self.make()
        self.assertTrue(s.apply("refine summary mention Kafka").startswith("ok."))
        self.assertIn("Kafka", s.cv["summary"])
        s.llm = scripted({'{"text": ""}': {"text": "Increased revenue 400%"}})
        self.assertIn("rejected", s.apply("refine summary boost it"))
        self.assertIn("Kafka", s.cv["summary"])          # unchanged

    def test_user_supplied_numbers_become_grounded(self):
        s = self.make()
        s.apply("summary Led a team of 12 engineers")
        s.llm = scripted({'{"text": ""}': {"text": "Led 12 engineers."}})
        self.assertTrue(s.apply("refine summary shorten").startswith("ok."))

    def test_save_and_unknown(self):
        s = self.make()
        self.assertIn("asha.docx", s.apply("save"))
        self.assertIn("unknown command", s.apply("frobnicate"))
        s.apply("quit")
        self.assertTrue(s.done)


class Evaluation(unittest.TestCase):
    """evaluate.py scoring against a truth file."""
    def test_evaluate_harness_with_scripted_model(self):
        import evaluate
        r = evaluate.evaluate(scripted(), os.path.join(HERE, "..", "sample", "resume_asha.txt"),
                              os.path.join(HERE, "..", "sample", "job_description.txt"),
                              os.path.join(HERE, "..", "sample", "resume_asha.truth.json"))
        self.assertTrue(r["extraction"]["email_ok"] and r["extraction"]["phone_ok"] and r["extraction"]["name_ok"])
        self.assertEqual(r["extraction"]["companies_precision_recall"], (1.0, 1.0))
        self.assertGreaterEqual(r["tailoring"]["ats_after"], r["tailoring"]["ats_before"] - 1)


class EndToEnd(unittest.TestCase):
    """Runs main.py as a user would (offline embeddings) and checks the output files."""
    def test_cli_run(self):
        llm = scripted()
        cli.check_ollama = lambda *a, **k: None
        cli.get_llm = lambda *a, **k: llm
        with tempfile.TemporaryDirectory() as d:
            rc = cli.main(["--resume", os.path.join(HERE, "..", "sample", "resume_asha.txt"),
                           "--jd", os.path.join(HERE, "..", "sample", "job_description.txt"),
                           "--out", d, "--embed-model", "bow", "--all-files", "--feedback", "skill add Kubernetes"])
            self.assertEqual(rc, 0)
            names = os.listdir(d)
            self.assertIn("asha_verma.docx", names)
            self.assertIn("asha_verma.job.json", names)


if __name__ == "__main__":
    unittest.main()
