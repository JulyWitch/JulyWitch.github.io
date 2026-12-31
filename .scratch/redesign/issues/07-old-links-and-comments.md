# 07: Old links and comments survive

**What to build:** A Reader following an old address lands on the moved page and finds the earlier comments.

**Blocked by:** 06

**Status:** done

- [x] Old unprefixed Persian addresses redirect under `/fa/`
- [x] Old `/en/` addresses redirect to the root
- [x] Giscus loads on Posts and matches each moved Post by its old pathname
- [x] Tests cover every old address

## Notes

- /, /posts/, /tags/, /search/ and /about/ were Persian and are now the English pages (each with a switch to Persian), so they cannot redirect. Old feed addresses serve feeds rather than redirect pages.
