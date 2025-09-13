# GitHub Repository Setup Guide

This guide will help you upload your ECG Upstroke Detection project to GitHub.

## Prerequisites

1. **GitHub Account**: Make sure you have a GitHub account at [github.com](https://github.com)
2. **Git Installed**: Ensure Git is installed on your system
3. **SSH Key or Personal Access Token**: For authentication with GitHub

## Step-by-Step Instructions

### 1. Create a New Repository on GitHub

1. Go to [GitHub.com](https://github.com) and sign in
2. Click the "+" icon in the top right corner
3. Select "New repository"
4. Fill in the repository details:
   - **Repository name**: `ecg-upstroke-detection` (or your preferred name)
   - **Description**: `Deep learning approach to detect systolic upstroke points in ECG signals`
   - **Visibility**: Choose Public or Private
   - **Initialize**: Do NOT check "Add a README file" (we already have one)
   - **Initialize**: Do NOT check "Add .gitignore" (we already have one)
   - **Initialize**: Do NOT check "Choose a license" (optional)
5. Click "Create repository"

### 2. Connect Local Repository to GitHub

After creating the repository, GitHub will show you commands to connect your local repository. Use these commands in your terminal:

```bash
# Add the remote repository (replace 'yourusername' with your GitHub username)
git remote add origin https://github.com/yourusername/ecg-upstroke-detection.git

# Rename the default branch to 'main' (if needed)
git branch -M main

# Push your code to GitHub
git push -u origin main
```

### 3. Alternative: Using SSH (Recommended)

If you have SSH keys set up with GitHub:

```bash
# Add the remote repository using SSH
git remote add origin git@github.com:yourusername/ecg-upstroke-detection.git

# Rename the default branch to 'main' (if needed)
git branch -M main

# Push your code to GitHub
git push -u origin main
```

### 4. Verify Upload

1. Go to your repository on GitHub
2. Verify that all files are uploaded correctly
3. Check that the README.md displays properly

## Repository Structure

Your uploaded repository should contain:

```
ecg-upstroke-detection/
├── .gitignore
├── README.md
├── requirements.txt
├── configs/
│   └── config.yaml
├── scripts/
│   ├── train.py
│   └── inference.py
├── src/
│   ├── data/
│   ├── models/
│   ├── utils/
│   └── visualization/
├── tests/
├── docs/
├── data/
├── artifacts/
└── models/
```

## Next Steps

After uploading to GitHub:

1. **Add Topics/Tags**: Go to your repository settings and add relevant topics like:
   - `ecg`
   - `deep-learning`
   - `pytorch`
   - `medical-ai`
   - `signal-processing`

2. **Create Releases**: When you have stable versions, create releases with version tags

3. **Enable Issues**: Use GitHub Issues for bug tracking and feature requests

4. **Add Contributing Guidelines**: Consider adding a CONTRIBUTING.md file

5. **Set up GitHub Actions**: For automated testing and CI/CD

## Troubleshooting

### Authentication Issues

If you get authentication errors:

1. **For HTTPS**: Use a Personal Access Token instead of password
   - Go to GitHub Settings > Developer settings > Personal access tokens
   - Generate a new token with repo permissions
   - Use this token as your password when prompted

2. **For SSH**: Make sure your SSH key is added to your GitHub account
   - Check: `ssh -T git@github.com`
   - If not working, add your SSH key to GitHub

### Push Issues

If you can't push:

1. Check if you have the correct remote URL:
   ```bash
   git remote -v
   ```

2. Make sure you're on the correct branch:
   ```bash
   git branch
   ```

3. Pull any changes first (if repository was initialized on GitHub):
   ```bash
   git pull origin main --allow-unrelated-histories
   ```

## Repository Settings

After creating the repository, consider these settings:

1. **Branch Protection**: Protect the main branch
2. **Issues**: Enable issues for bug tracking
3. **Wiki**: Enable if you want to add more documentation
4. **Discussions**: Enable for community discussions
5. **Pages**: Enable if you want to create a project website

## License

Consider adding a license file (e.g., MIT License) to your repository to clarify how others can use your code.

---

**Note**: Replace `yourusername` with your actual GitHub username in all the commands above.
