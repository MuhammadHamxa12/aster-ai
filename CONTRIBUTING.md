# Contribution workflow

Start every feature or fix from the current `main`. Use lowercase branch names
with short, hyphen-separated words.

| Change | Example branch |
| --- | --- |
| Feature | `feature/chat-export` |
| Bug fix | `fix/version-lookup` |
| Documentation | `docs/local-model-setup` |
| Maintenance | `chore/update-dependencies` |

```powershell
git switch main
git pull --ff-only origin main
git switch -c feature/chat-export
```

Run the relevant checks and commit the change on the feature branch. Push the
branch and open a pull request with `main` as the base.

```powershell
.\.venv\Scripts\python.exe manage.py test
git push -u origin feature/chat-export
```

Merge the pull request after its checks pass. Sync local `main` before
starting the next branch.

```powershell
git switch main
git pull --ff-only origin main
```
