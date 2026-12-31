# Redesign the personal site

Status: ready-for-agent

Vocabulary: see `GLOSSARY.md`. Stack decision: see ADR 0001.

## Problem Statement

The site looks like a stock blog theme. It does not tell a Client what Sajad offers or how to book time. It shows a Recruiter little proof of skill. An unfinished redesign contains placeholder projects and case studies drawn from employer work, which must not be published.

## Solution

A modern bilingual product-studio style site. The first screen states what Sajad builds and offers "Book a call". Open-source projects are the proof of skill. The blog stays, with all existing Posts.

## User Stories

1. As a Client, I want to understand on the first screen what Sajad builds, so that I can decide whether to keep reading.
2. As a Client, I want a "Book a call" button on the first screen and in the navigation, so that I can act at any point.
3. As a Client, I want to see the services (mobile apps, web apps and landing pages, AI features), so that I can match them to my need.
4. As a Client, I want to see how Sajad works in three steps, so that I know what happens after I book.
5. As a Client, I want to pick a free 30-minute slot for an Intro call, so that I do not need to exchange messages first.
6. As a Client whose network blocks Google, I want email and Telegram next to the booking area, so that I can still make contact.
7. As a Client, I want to see real screenshots of projects, so that I can judge quality.
8. As a Recruiter, I want links to GitHub, LinkedIn and Stack Overflow, so that I can verify skill.
9. As a Recruiter, I want to open an Open-source project directly on GitHub, pub.dev or its live demo, so that I can inspect it.
10. As a Recruiter, I want to see popularity figures (GitHub stars, or pub.dev likes for the snack bar library), so that I can gauge adoption.
11. As a Recruiter, I want to see Sajad's photo, so that I know who I am contacting.
12. As a Reader, I want a Blog link in the navigation, so that I can reach the Posts.
13. As a Reader, I want the latest three Posts on the home page, so that I see recent writing.
14. As a Reader, I want a list of all Posts in my language, so that I can browse.
15. As a Reader, I want to filter Posts by tag, so that I find related writing.
16. As a Reader, I want to search Posts in English and Persian, so that I find a topic.
17. As a Reader, I want a table of contents on a Post, so that I can jump to a section.
18. As a Reader, I want to copy code blocks with one action, so that I can reuse them.
19. As a Reader, I want to comment on a Post, so that I can respond.
20. As a Reader, I want existing comment threads to stay on their Posts, so that earlier discussion is not lost.
21. As a Reader, I want an RSS feed per language, so that I can subscribe.
22. As a Reader following an old link, I want to land on the moved page, so that bookmarks keep working.
23. As a Persian visitor, I want the whole site in right-to-left Persian with a Persian font, so that it reads naturally.
24. As a visitor, I want English by default and a language switch, so that I can choose.
25. As a visitor, I want a dark theme by default and a light toggle that is remembered, so that reading is comfortable.
26. As a visitor on a phone, I want every page to fit the screen, so that I can use the site.
27. As a keyboard or screen-reader user, I want reachable controls, visible focus and image descriptions, so that I can use the site.
28. As a visitor who prefers reduced motion, I want animations off, so that I am not disturbed.
29. As a visitor on a slow connection, I want pages to load fast, so that I do not leave.
30. As a visitor, I want an About page linked in the footer, so that I can learn why the blog exists.
31. As a searcher, I want correct titles, descriptions, language alternates, social previews and a sitemap, so that I find the right page.
32. As the site owner, I want to add a Post by adding a Markdown file, so that writing stays easy.
33. As the site owner, I want project figures fetched at build time, so that I do not edit numbers by hand.
34. As the site owner, I want a build to succeed when GitHub or pub.dev is unreachable, so that publishing is not blocked.
35. As the site owner, I want to keep my analytics, so that traffic history continues.
36. As the site owner, I want to preview a branch locally before anything deploys, so that I approve the result.
37. As the site owner, I want no employer, job date or job metric on any page, so that the site does not expose work history.

## Implementation Decisions

- Rebuild in Astro with Tailwind. Static output, hosted on GitHub Pages with the current custom domain. Theme and previous generator are removed.
- Visual direction: clean product studio (large type, generous space, framed screenshots, light motion), a few small developer touches. It replaces the terminal style.
- English is served at the root, Persian under `/fa/`.
- Redirects: old Persian addresses without a prefix move under `/fa/`; old `/en/` addresses move to the root. The host is static, so redirects are generated pages. The root itself becomes the English home.
- Comments: Giscus stays. It currently matches threads by pathname, so each moved Post must keep matching its old pathname.
- Home sections in order: hero, services, how I work, open-source projects, latest Posts, book a call, footer.
- Hero headline: "I build mobile and web apps that ship fast." Subline: "Software engineer for teams that need Flutter, React Native or Next.js, with AI built in." Photo is the GitHub avatar. Persian copy is drafted for owner review.
- Projects: fastest icon search engine, animated_snack_bar, Dururu, slidable_text_field, Theos. Cards link out; there are no detail pages. animated_snack_bar shows pub.dev likes; the others show GitHub stars.
- Screenshots come from the real projects. Dururu has none in its repository; capture them from a release build against a public Subsonic demo server, else ask the owner.
- Booking: Google Calendar appointment schedule, button plus embed. The booking link is one configuration value; use a placeholder until the owner supplies it.
- Public contacts: email, Telegram, GitHub, LinkedIn, Stack Overflow. No phone number.
- Blog keeps Giscus, RSS, tags, code copy, table of contents and Google Analytics. Search moves to Pagefind. Share buttons and breadcrumbs are dropped.
- About page keeps the Persian text and gains a short English version, without job history.
- Existing uncommitted Post and configuration edits are preserved.
- Case studies and placeholder projects are backed up outside the repository, then deleted.
- Work happens on branch `redesign`. Merge to `master` needs owner approval. The deploy workflow is updated for the new build.

## Testing Decisions

- One seam: the built static site, served locally and driven by Playwright. No unit tests of components.
- Tests assert what a visitor sees: home section order, the booking link, theme toggle persistence, language switch and text direction, every old address reaching its new page, Posts and RSS present per language, search returning results, project cards with correct destinations, no horizontal overflow on a phone viewport, and absence of employer names on every page.
- Google Calendar, Giscus, analytics and figure sources are external: check that the site requests or links them correctly, not their behavior.
- No prior tests exist in the repository.

## Out of Scope

- Pricing, testimonials, client logos, statistics.
- Project detail pages and case studies.
- A resume download.
- New Posts or edits to Post text.
- Creating the Google Calendar schedule.

## Further Notes

- Reference for quality and structure: intentux.com. Do not copy its content or assets.
