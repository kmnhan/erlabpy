# Settings

In ImageTool or the Manager, open {menuselection}`File --> Settings`
on Windows or Linux. On macOS, open the preferences from the
application menu.

A change takes effect immediately. Closing the window keeps it.
{guilabel}`Revert Changes` restores the settings in both scopes to
their values when you opened the window.

| Scope | Where it applies |
| --- | --- |
| {guilabel}`User` | Defaults for this user. Resetting one setting restores the application default. |
| {guilabel}`Workspace` | Overrides for the open Manager workspace. Check a setting to save it in the `.itws` file. |

{guilabel}`Visualization` sets the colormap, gamma, cursor colors, and the
plot background. {guilabel}`ktool` and {guilabel}`Angle calculator` supply
defaults for new windows.

{guilabel}`Figure Composer` sets the
{ref}`stylesheets and export defaults <figure-composer-styles>`.
For labels you reuse, enter one phrase per line under
{guilabel}`Custom label completions`. These appear after the built-in
suggestions.

## I/O

{guilabel}`I/O` sets the initial folder and loader for file dialogs and
Data Explorer. Clearing a box under {guilabel}`Enabled plugins` in the
user settings hides that loader in the interface.
{func}`erlab.io.load` and saved operations can still use it.

## Security

The {guilabel}`Security` page is available in the {guilabel}`User` scope.

(options-trusted-workspace-folders)=

### Trusted workspace folders

A workspace in a trusted folder **or any of its subfolders** can run
stored code without review. Use {guilabel}`Add Folder…` for a dedicated
analysis folder that only you or trusted collaborators can modify.
Keep downloads and temporary files outside it. To stop trusting a
folder, select it and choose {guilabel}`Remove`.

### Saved workspace approvals

{guilabel}`Reset Saved Trust…` removes approvals that ERLab stored for previously saved
workspaces. It does not remove entries from {guilabel}`Trusted workspace folders`.

See {ref}`imagetool-manager-code-trust` for the workspace status values and
{ref}`how-to-gui-review-workspace-code` for per-workspace review.
