# Run this script from the project root after Git is installed.
# Replace RepoName if needed, or pass it as an argument.
param(
    [string]$GitHubUsername = 'chara129',
    [string]$RepoName = 'auto-scaling-ml-platform'
)

Write-Host "Initializing local git repository..."
git init

Write-Host "Adding all files..."
git add .

Write-Host "Committing with message: Initial commit"
git commit -m 'Initial commit'

Write-Host "Setting main branch and remote origin..."
git branch -M main
git remote add origin "https://github.com/$GitHubUsername/$RepoName.git"

Write-Host "Pushing to GitHub..."
git push -u origin main

Write-Host "Done. If the remote does not exist, create the GitHub repo first or use the GitHub website."