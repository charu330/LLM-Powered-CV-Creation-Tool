# How the CV was tailored

Target job: **Backend Engineer**

| Role | Model | Did |
|---|---|---|
| Model A, drafter | `gemma3:1b` | parsed the job post, split job headers, drafted every rewrite |
| Model B, reviewer | `llama2` | keyword review (stage 1), then fact-checked every draft (stage 2) |
| Retrieval, LlamaIndex | `nomic-embed-text` | indexed every finished fact, ranked them against each job requirement (orders bullets, picks what to drop for one page; writes no text) |

## Stage 1 - Model B reviews the job keywords against the CV
- Evidenced in the CV: Java, Spring Boot, SQL, PostgreSQL, Kafka, Docker, AWS, Redis, REST APIs, Microservices
- Gaps (not in the CV, never inserted): Kubernetes, Jenkins

## Stage 2 - Model A drafts, Model B fact-checks
Drafts checked by Model B: 2 | rejected: 0 | retries sent back to Model A: 5 | accepted: 2 (of which unchanged text: 0) | reviewer unavailable: 0

### Summary sentence 1  -  kept original
- Original: Backend engineer with 5 years of experience building data services.
- Draft 1 (Model A): Developed data services utilizing five years of experience constructing and maintaining backend systems
  - deterministic guards: dropped or altered the number(s) ['5']
- Draft 2 (Model A): Developed data services with five years of experience building
  - deterministic guards: dropped or altered the number(s) ['5']

### Senior Software Engineer - Northwind Retail #1  -  REWRITTEN
- Original: Built Java and Spring Boot microservices that process 2 million orders per day
- Draft 1 (Model A): Developed Java and Spring Boot microservices for processing 2 million orders daily
  - deterministic guards: passed
  - Model B: accepted: flagged words are in the CV: developed
- **Final:** Developed Java and Spring Boot microservices for processing 2 million orders daily

### Senior Software Engineer - Northwind Retail #2  -  kept original
- Original: Reduced API latency by 35% by adding Redis caching and tuning SQL queries
- Draft 1 (Model A): Improved API response times significantly through the implementation of Redis caching and optimized SQL query tuning, achieving a 35% reduction in latency.
  - deterministic guards: changed what the number refers to ['by 35%']
- Draft 2 (Model A): Implemented Redis caching and optimized SQL queries to reduce API latency by 35%
  - deterministic guards: dropped content words ['adding', 'tuning'] (meaning drift)

### Senior Software Engineer - Northwind Retail #3  -  kept original
- Original: Mentored 3 junior engineers and led weekly code reviews
- Draft 1 (Model A): Guided three junior engineers and oversaw weekly code reviews across multiple projects
  - deterministic guards: dropped or altered the number(s) ['3']
- Draft 2 (Model A): Guided three junior engineers and oversaw weekly code reviews
  - deterministic guards: dropped or altered the number(s) ['3']

### Software Engineer - Contoso Labs #1  -  kept original
- Original: Developed REST APIs in Python and Flask for an inventory platform
- Draft 1 (Model A): Designed and implemented Java-based REST APIs utilizing Spring Boot, SQL, PostgreSQL, Kafka, Docker, AWS, Redis, and REST APIs for the inventory platform.
  - deterministic guards: dropped named terms ['Python', 'Flask']
- Draft 2 (Model A): Designed and implemented REST APIs using Java and Spring Boot for an inventory platform
  - deterministic guards: dropped named terms ['Python', 'Flask']

### Software Engineer - Contoso Labs #2  -  REWRITTEN
- Original: Migrated a monolith to Docker containers on AWS, cutting deployment time from 2 hours to 20 minutes
- Draft 1 (Model A): Implemented a migration of a monolithic application to Docker containers on AWS, reducing deployment time from 2 hours to 20 minutes
  - deterministic guards: passed
  - Model B: accepted: flagged words are in the CV: reducing
- **Final:** Implemented a migration of a monolithic application to Docker containers on AWS, reducing deployment time from 2 hours to 20 minutes

### Software Engineer - Contoso Labs #3  -  kept original
- Original: Wrote unit tests with PyTest, raising coverage to 85%
- Draft 1 (Model A): Developed comprehensive unit tests utilizing PyTest, achieving a coverage level of 85%
  - deterministic guards: changed what the number refers to ['to 85%']
- Draft 2 (Model A): Developed unit tests with PyTest, achieving coverage of 85%
  - deterministic guards: changed what the number refers to ['to 85%']

## Evidence found by LlamaIndex - the candidate's closest facts for each job requirement
Similarity is cosine similarity (0-1). A low score means the CV has no close match; it is NOT a claim the skill exists.

- **Design and build scalable microservices** -> 0.61  [Senior Software Engineer - Northwind Retail] Developed Java and Spring Boot microservices for processing 2 million orders daily
- **Improve latency and reliability of order processing** -> 0.63  [Senior Software Engineer - Northwind Retail] Reduced API latency by 35% by adding Redis caching and tuning SQL queries
- **Participate in code reviews and mentor teammates** -> 0.68  [Senior Software Engineer - Northwind Retail] Mentored 3 junior engineers and led weekly code reviews
- **Java** -> 0.53  no close match in the CV
- **Spring Boot** -> 0.49  no close match in the CV
- **SQL** -> 0.53  no close match in the CV
- **PostgreSQL** -> 0.51  no close match in the CV
- **Kafka** -> 0.34  no close match in the CV
- **Docker** -> 0.58  [Software Engineer - Contoso Labs] Implemented a migration of a monolithic application to Docker containers on AWS, reducing deployment
- **Kubernetes** -> 0.51  no close match in the CV
- **AWS** -> 0.57  [Software Engineer - Contoso Labs] Implemented a migration of a monolithic application to Docker containers on AWS, reducing deployment
- **Redis** -> 0.53  no close match in the CV
- **Jenkins** -> 0.42  no close match in the CV
- **REST APIs** -> 0.67  [Software Engineer - Contoso Labs] Developed REST APIs in Python and Flask for an inventory platform
- **Microservices** -> 0.56  [Senior Software Engineer - Northwind Retail] Developed Java and Spring Boot microservices for processing 2 million orders daily

## Bullet order - by relevance to the job (LlamaIndex similarity x100 to the closest job requirement; most relevant first)

### Summary sentences  (order unchanged)
1. [56 sim] Backend engineer with 5 years of experience building data services. - closest requirement: Design and build scalable microservices

### Senior Software Engineer - Northwind Retail
1. [68 sim] Mentored 3 junior engineers and led weekly code reviews - closest requirement: Participate in code reviews and mentor teammates
2. [63 sim] Reduced API latency by 35% by adding Redis caching and tuning SQL queries - closest requirement: Improve latency and reliability of order processing
3. [61 sim] Developed Java and Spring Boot microservices for processing 2 million orders daily - closest requirement: Design and build scalable microservices

### Software Engineer - Contoso Labs  (order unchanged)
1. [67 sim] Developed REST APIs in Python and Flask for an inventory platform - closest requirement: REST APIs
2. [59 sim] Implemented a migration of a monolithic application to Docker containers on AWS, reducing deployment time from - closest requirement: Design and build scalable microservices
3. [53 sim] Wrote unit tests with PyTest, raising coverage to 85% - closest requirement: Design and build scalable microservices

## Result
- Rewritten: 2, kept original: 5
- ATS score: 81 -> 85 (keywords 85% -> 85%, structure 71% -> 86%)
- Still missing: Kubernetes, Jenkins
