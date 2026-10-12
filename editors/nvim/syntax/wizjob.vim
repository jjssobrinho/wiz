" Vim syntax file for wiz job files (*.job).
" Mirrors editors/vscode/syntaxes/wizjob.tmLanguage.json; keep them in sync.

if exists("b:current_syntax")
  finish
endif

syn case match

" Values: also matched inside double-quoted strings (expressions).
syn match wizjobNumber    /\%([A-Za-z0-9_.]\)\@<![-+]\=\%(\d\+\.\=\d*\|\.\d\+\)\%([eE][-+]\=\d\+\)\=\>/
syn match wizjobVector    /\<[A-Z][A-Z0-9_]*\>/
syn match wizjobConstant  /\<\%(none\|true\|false\|yes\|no\|on\|off\)\>[(=]\@!/
syn match wizjobFunction  /\<\%(list\|range\|vec\|sqrt\|abs\|exp\|log\|sin\|cos\|tan\|floor\|ceil\|round\|arctan2\|minimum\|maximum\|where\)\ze\s*(/
syn match wizjobVariable  /\$\h\w*/
syn match wizjobVariable  /\${\h\w*}/
syn match wizjobEscape    /\$\$/

" key=value: the key, not '=='.
syn match wizjobKey       /\<\h\w*\ze=[=]\@!/
syn match wizjobContinuation /\\\ze\s*\%(#.*\)\=$/

syn region wizjobString   start=/"/ skip=/\\[\\"]/ end=/"\|$/
      \ contains=wizjobStringEscape,wizjobNumber,wizjobVector,wizjobConstant,wizjobFunction,wizjobVariable,wizjobEscape
syn match wizjobStringEscape /\\[\\"]/ contained

" A module at column 1; an action follows only the modules that declare actions.
syn match wizjobModule    /^\h\w*/
syn match wizjobModule    /^\%(attributes\|traces\)\>/ nextgroup=wizjobAction skipwhite
syn match wizjobAction    /\h\w*\>[=]\@!/ contained

syn match wizjobComment   /#.*$/ contains=@Spell

hi def link wizjobComment       Comment
hi def link wizjobModule        Statement
hi def link wizjobAction        Statement
hi def link wizjobKey           Identifier
hi def link wizjobString        String
hi def link wizjobStringEscape  SpecialChar
hi def link wizjobNumber        Number
hi def link wizjobConstant      Constant
hi def link wizjobVariable      PreProc
hi def link wizjobEscape        SpecialChar
hi def link wizjobVector        Type
hi def link wizjobFunction      Function
hi def link wizjobContinuation  Special

let b:current_syntax = "wizjob"
