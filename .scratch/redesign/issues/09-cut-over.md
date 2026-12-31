# 09: Cut over

**What to build:** The owner previews the finished site and approves it for deployment.

**Blocked by:** 05, 07, 08

**Status:** needs-owner

- [x] Previous generator and theme are removed
- [ ] Deploy workflow builds Astro and keeps the custom domain
- [x] No horizontal overflow on a phone viewport; keyboard and focus work
- [x] Pages load fast (check with Lighthouse)
- [ ] No employer name, job date or job metric on any page, including Post text and About
- [ ] Owner approves a local preview before any merge to `master`

## Notes

- Deploy workflow is updated but has not run on GitHub. `npm run build` output does include CNAME.
- Lighthouse (local, mobile): home 100, /fa/ 99, blog 99, a Post 98 performance. One earlier cold run scored the home page 71.
- Employer names: no list was available, so names were not checked (see tests/employer-denylist.local.txt in the README). Post text and Persian About contain career-time remarks, left unedited. The LinkedIn URL slug contains what may be a company name.
- Owner approval is pending.
