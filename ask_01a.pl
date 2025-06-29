man(peter).
man(jimmy).
woman(helen).

?- man(peter).
?- \+ man(peter).
?- woman(helen).
?- \+ woman(helen).
?- \+ \+ woman(helen).
?- \+ woman(peter).
?- \+ woman(jenny).
?- \+ man(jenny).
?- man(peter), man(jimmy).
?- man(peter), \+ man(jimmy).
?- man(peter); \+ man(jimmy).
?- man(X).
?- \+man(X).
?- woman(X).
?- \+ woman(X).
?- \+ \+ woman(X).
?- man(X); woman(X).
?- woman(X); man(X).
?- man(X), \+ woman(X).
?- \+ woman(X), man(X).
?- \+ woman(X); man(X).




