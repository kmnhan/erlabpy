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

## Display and figures

{guilabel}`Visualization` sets the colormap, gamma, cursor colors and plot
background. {guilabel}`ktool` and {guilabel}`Angle calculator` supply
defaults for new windows.

{guilabel}`Figure Composer` sets the
{ref}`stylesheets and export defaults <figure-composer-styles>`.
For labels you reuse, enter one phrase per line under
{guilabel}`Custom label completions`. These appear after the built-in
suggestions.

## File loading

{guilabel}`I/O` sets the initial folder and loader for file dialogs and
Data Explorer. Clearing a box under {guilabel}`Enabled plugins` in the
user settings hides that loader in the interface.
{func}`erlab.io.load` and saved operations can still use it.

(options-trusted-workspace-folders)=

## Trusted workspace folders

Under {guilabel}`User`, open {guilabel}`Security`. Every workspace in
a trusted folder **and its subfolders** can run stored code without a
review. Choose a dedicated folder that only you or trusted collaborators
can change. Keep downloads and temporary files outside it.

{guilabel}`Reset Saved Trust…` removes saved approvals for individual
workspaces. Trusted folders stay on the list until you remove them.
See {ref}`imagetool-manager-code-trust` for the approval shown when a
workspace opens.
