"""Prompts. Kept short and single-purpose because Gemma 3 1B follows narrow instructions best.
JSON examples are passed as template variables ({shape}) so LangChain does not treat their braces as placeholders."""

EXTRACT_SYSTEM = (
    "You extract facts from a resume. Use ONLY information written in the text. "
    "Never invent employers, dates, degrees, skills or numbers. If something is missing use an empty string or empty list. "
    "Reply with one JSON object only."
)
EXTRACT_HUMAN = (
    "Extract the following from this resume: {task}\n\nJSON shape:\n{shape}\n\nRESUME TEXT:\n{text}\n{hint}"
)

# (key, task description, JSON shape example). Placeholders like <degree> (instead of empty strings) stop a 1B model
# from echoing blank entries; anything that is not in the source text is removed by the grounding filters anyway.
EXTRACT_FIELDS = [
    ("contact", "the candidate's full name and location (city/country)",
     '{"name": "<full name>", "location": "<city, country>"}'),
    ("education", "every education entry (degree, institution, dates, extra details). Do not return blank entries",
     '{"education": [{"degree": "<degree>", "institution": "<university or school>", "dates": "<years>", "details": "<field or honours>"}]}'),
    ("experience", "every job: title, company, dates and its achievement/responsibility bullet points (copy ALL the bullets of each job)",
     '{"experience": [{"title": "<job title>", "company": "<employer>", "dates": "<dates>", "bullets": ["<bullet text>"]}]}'),
    ("skills", "all technical and professional skills as a flat list of short strings",
     '{"skills": ["<skill>"]}'),
    ("achievements", "awards, certifications and standout achievements that are not part of a job bullet",
     '{"achievements": ["<achievement>"]}'),
    ("projects", "personal/academic projects (name and one-line description)",
     '{"projects": [{"name": "<project name>", "description": "<one line>"}]}'),
]

JD_SYSTEM = (
    "You analyse a job posting. Use ONLY the posting text. Keywords must be short skill/tool/domain phrases that "
    "literally appear in the posting. Reply with one JSON object only."
)
JD_HUMAN = (
    "Extract the job title, company, required skills, preferred (nice-to-have) skills, responsibilities and ATS keywords.\n\n"
    "JSON shape:\n{shape}\n\nJOB POSTING:\n{text}\n{hint}"
)
JD_SHAPE = ('{"title": "", "company": "", "required_skills": [""], "preferred_skills": [""], '
            '"responsibilities": [""], "keywords": [""]}')

REVIEW_SYSTEM = (
    "You compare a candidate's resume facts with job keywords. Only call a keyword 'evidenced' if the candidate's "
    "facts clearly show it. Reply with one JSON object only."
)
REVIEW_HUMAN = (
    "JOB KEYWORDS: {keywords}\n\nCANDIDATE FACTS:\n{facts}\n\n"
    "List which keywords are evidenced by the candidate facts and which are gaps.\n"
    'JSON shape: {shape}\n{hint}'
)
REVIEW_SHAPE = '{"evidenced": [""], "gaps": [""]}'

SUMMARY_SYSTEM = (
    "You write the 2-sentence professional summary at the top of a CV. Describe the candidate's overall profile "
    "(role, strongest skills, what they are good at). Do NOT list jobs or employers and do NOT copy bullet points. "
    "Use ONLY the facts given; never invent numbers, employers or skills. No first-person pronouns. "
    "Reply with one JSON object only."
)
SUMMARY_HUMAN = (
    "TARGET ROLE: {role}\nCANDIDATE'S CURRENT/LATEST ROLE: {latest}\nCANDIDATE SKILLS: {skills}\n"
    "KEYWORDS TO WORK IN (only where truthful): {keywords}\nNOTABLE: {notable}\n\n"
    '{feedback}Write the summary (about 35 words). JSON shape: {shape}\n{hint}'
)
SUMMARY_SHAPE = '{"summary": ""}'

BULLETS_SYSTEM = (
    "You rewrite ONE CV bullet point for a target job. Keep every fact and every number exactly as given; never add "
    "new numbers, tools, employers or claims. Do not add adjectives such as 'robust' or 'scalable'. This is a LIGHT "
    "EDIT, not a new sentence: reuse the original's own words and nouns, copy every number and tool name unchanged, and "
    "change only (a) the order of clauses so the part most relevant to the target job comes first, and (b) the opening "
    "verb, using a close synonym. Do not drop any clause. Keep it to one sentence of similar length. "
    "Reply with one JSON object only."
)
BULLETS_SYSTEM_REFRAME = (
    "You tailor ONE CV bullet point to a target job. Keep every fact, every number and every tool name exactly as given; "
    "never add numbers, tools, protocols, employers or achievements the bullet does not state. Then make the bullet speak "
    "the target job's language: wherever the bullet already describes the same kind of work as one of the TARGET KEYWORDS, "
    "use that keyword (for example a bullet about alerts may say 'alerting' or 'incident response' if the job asks for it). "
    "Use at least one target keyword when the bullet supports it, and skip any keyword it does not support. Start with a "
    "strong action verb, keep one sentence of similar length, no adjectives such as 'robust' or 'scalable'. "
    "Reply with one JSON object only."
)
BULLETS_HUMAN = (
    "ROLE: {title} at {company}\nTARGET KEYWORDS (use only if this bullet already says the same thing): {keywords}\n"
    "NUMBERS THAT MUST APPEAR EXACTLY AS WRITTEN: {keep}\n\n"
    "ORIGINAL BULLET: {bullet}\n{feedback}\nRewrite it. JSON shape: {shape}\n{hint}"
)
BULLETS_SHAPE = '{"bullet": "<rewritten bullet>"}'

REFINE_SYSTEM = (
    "You edit one piece of CV text following the user's instruction. Keep facts and numbers that are in the "
    "ALLOWED FACTS; never add new ones. Reply with one JSON object only."
)
REFINE_HUMAN = (
    "CURRENT TEXT:\n{current}\n\nINSTRUCTION: {instruction}\n\nALLOWED FACTS:\n{facts}\n\n"
    'JSON shape: {shape}\n{hint}'
)
REFINE_SHAPE = '{"text": ""}'

JUDGE_SYSTEM = (
    "You are a strict fact-checker for CV edits. You are given an ORIGINAL text, its REWRITE and the list of NEW WORDS "
    "the rewrite contains. Plain rephrasing (synonyms, verbs, connectors) is fine. NOT fine: a new tool, technology, "
    "number, scope, employer or achievement claim, or promotional words such as 'robust', 'scalable' or 'cutting-edge' "
    "that the original does not support. Reply with one JSON object only."
)
JUDGE_HUMAN = (
    "ORIGINAL: {original}\n\nREWRITE: {rewrite}\n\nNEW WORDS in the rewrite: {new_words}\n\n"
    "Is any of the NEW WORDS an unsupported new fact or claim?\nJSON shape: {shape}\n{hint}"
)
JUDGE_SHAPE = '{"adds_new_facts": "yes or no", "offending_words": ["<word>"], "reason": "<one short sentence>"}'

SUMMARY_REWRITE_SYSTEM = (
    "You tailor the professional summary of a CV to a target job. Rewrite the ORIGINAL SUMMARY so it reads naturally for "
    "the target role, mirroring the job's wording only where the original already says the same thing. Keep every number. "
    "Never add skills, tools, numbers or claims that are not in the original summary or the skills list. "
    "Reply with one JSON object only."
)
SUMMARY_REWRITE_HUMAN = (
    "TARGET ROLE: {role}\nJOB EMPHASIS: {emphasis}\nKEYWORDS THE CANDIDATE DOES HAVE: {keywords}\n\n"
    "NUMBERS THAT MUST APPEAR EXACTLY AS WRITTEN: {keep}\nSKILLS LIST (for reference): {skills}\n\nORIGINAL SUMMARY: {original}\n\n"
    '{feedback}Rewrite it in at most 60 words. JSON shape: {shape}\n{hint}'
)

HEADER_SYSTEM = (
    "You split ONE resume job-header line into the job title and the company. Copy the words exactly as written; "
    "do not add, drop or reorder words. Reply with one JSON object only."
)
HEADER_HUMAN = "HEADER LINE: {line}\n\nJSON shape: {shape}\n{hint}"
HEADER_SHAPE = '{"title": "<job title>", "company": "<employer>"}'


