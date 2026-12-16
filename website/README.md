# Bweh website

A plain static site with no build step: `index.html` (overview and download), `help.html` (shows the app's F1 guide)
and `style.css`. Light and dark follow the visitor's system setting.

Everything in this folder is public. Don't put names, local paths or anything unlicensed here.

**Preview:** `help.html` loads the guide with `fetch`, so open the folder through a local web server, not by
double-clicking the file:

```
copy ..\QUICK_START.txt quick_start.txt
python -m http.server 8765 --directory .
```

## Before it goes live

- [x] The release snapshot copies this folder to the public repo, plus `QUICK_START.txt` as `quick_start.txt`.
      GitHub Pages only serves a repo's root or `/docs`, so either copy the folder there or deploy it with a
      small Pages workflow.
- [ ] A way to publish website-only changes between releases.
- [x] Download buttons → the public repo's `releases/latest`; fill in VERSION and SIZE.
- [ ] Every download link (site, Discord, video description) points at GitHub Releases, never a Dropbox link.
      GitHub counts each file's downloads (`download_count` in the releases API), which gauges interest
      without collecting anything about who downloaded.
- [x] Footer links: source code, changelog.
- [x] The walkthrough video embed (see the comment in `index.html`).
- [ ] Real screenshots for the four steps (no players' faces or names you haven't cleared).
- [ ] Domain: buy it (domain only, no GoDaddy hosting), add a `CNAME` file here, point DNS at GitHub Pages, turn
      on HTTPS.
- [ ] Look and feel pass: fonts, colours, a logo.
