# WorkoutBuddy Agent Guidelines

## Branching and Workflow

- **We work on `main`.** Make changes and commit directly on `main` in this repository instead of creating feature branches or separate worktrees, unless explicitly asked otherwise.
- Keep commits small, self-contained, and verified before committing.
- Include `Co-authored-by` and `Signed-off-by` trailers using the repository's configured `git config user.name` and `git config user.email`.

## Verification

- **Swift core unit tests:**
  ```sh
  cd ios/WorkoutCore && swift test
  ```
- **iOS Simulator build:**
  ```sh
  xcodebuild -project ios/WorkoutBuddy.xcodeproj -scheme WorkoutBuddy -destination 'generic/platform=iOS Simulator' build CODE_SIGNING_ALLOWED=NO
  ```
- **Native macOS smoke harness (`ModelSmoke`):**
  ```sh
  xcodebuild -project ios/WorkoutBuddy.xcodeproj -scheme ModelSmoke -destination 'platform=macOS' build CODE_SIGNING_ALLOWED=NO
  ```
- **Python pipeline tests:**
  ```sh
  python3 -m unittest discover -s tests
  ```
