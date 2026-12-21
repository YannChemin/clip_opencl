#!/usr/bin/env bash
set -e
# Undo the most recent commit but keep the changes in the working tree
git reset HEAD~
# List all changed files (including new, modified, and deleted)
changed=$(git status --porcelain | awk '{print $2}')
# If there are no changes, exit
if [ -z "$changed" ]; then
  echo "No changes to split."; exit 0
fi
# Commit each change individually (grouping by file for simplicity)
for f in $changed; do
  git add "$f"
  git commit -m "Add $f"
  git push
done
