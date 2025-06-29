father_of(george,bill).
father_of(george,bob).
father_of(bill,jimmy).

?- father_of(george,Child).
?- father_of(_,_).
?- father_of(george,X),father_of(X,Grandchild).
?- father_of(george,_X), father_of(_X,Grandchild).
?- father_of(Father,bob).
?- father_of(X,jimmy), father_of(Grandfather,X).
?- father_of(_X,jimmy), father_of(Grandfather,_X).



mother_of(helen,peter).
mother_of(helen,jimmy).
mother_of(jenny,george).


?- mother_of(helen,peter).
?- mother_of(helen,X).
?- mother_of(X,peter).
?- mother_of(X,Y).
?- mother_of(X,X).
?- mother_of(X,_).
?- mother_of(_,_).
?- mother_of(_).
?- mother_of(_,_,_).
?- mother_of(X,Y1), mother_of(X,Y2).
?- mother_of(X,Y1), mother_of(X,Y2), \+ Y1==Y2.
?- mother_of(_A,B1), mother_of(_A,B2), \+ B1==B2.
?- mother_of(_,C1), mother_of(_,C2), \+ C1==C2.
?- mother_of(_F,G1), mother_of(_F,G2), G1@<G2.


