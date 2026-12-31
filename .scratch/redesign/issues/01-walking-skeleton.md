# 01: Walking skeleton: English home in Astro

**What to build:** A visitor opens the new English home page and sees the hero (agreed headline, subline, GitHub photo), navigation and footer contacts, in dark or light theme. Start on branch `redesign` and make room first.

**Blocked by:** None (can start immediately)

**Status:** needs-owner

- [x] Work is on branch `redesign`; existing uncommitted Post and configuration edits are preserved
- [x] Case studies and placeholder projects are backed up outside the repository, then removed
- [x] Astro with Tailwind builds a static site with the home page
- [x] Hero shows headline, subline and photo; 'Book a call' is in the hero and navigation
- [x] Footer links email, Telegram, GitHub, LinkedIn, Stack Overflow; no phone number
- [x] Dark is default; the light toggle is remembered
- [x] Playwright runs against the built site and covers the above
- [ ] CI builds the branch without deploying

## Notes

- Post edits are untouched. The uncommitted config.yaml edits (Projects menu) went away with Hugo (ticket 09); a copy is in ../JulyWitch-redesign-backup.
- CI is written (.github/workflows/gh-pages.yaml, deploys only from master) but has not run: nothing was pushed.
