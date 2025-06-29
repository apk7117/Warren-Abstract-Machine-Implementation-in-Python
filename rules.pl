man(peter).
man(jimmy).
man(tim).
man(john).
woman(helen).
woman(jenny).
woman(mary).
parent_of(peter,jenny).
parent_of(helen,peter).
parent_of(jenny,tim).
parent_of(jenny,john).
parent_of(jenny,mary).


father_of(X,Y):- parent_of(X,Y), man(X).
mother_of(X,Y):- parent_of(X,Y), woman(X).
grandmother_of(X,Y):- mother_of(X,Z), parent_of(Z,Y).
grandfather_of(X,Y):- parent_of(X,Z), parent_of(Z,Y), man(X).
son_of(X,Y):- parent_of(Y,X), man(X).
daughter_of(X,Y):-parent_of(Y,X), woman(X).
brother_of(X,Y):-son_of(X,Z), parent_of(Z,Y), \+ X==Y.
sister_of(X,Y):- daughter_of(X,Z), parent_of(Z,Y), \+ X==Y.

?-father_of(X,Y).
?-mother_of(X,Y).
?-son_of(X,Y).
?-grandmother_of(X,Y).
?-grandfather_of(X,Y).
?-daughter_of(X,Y).
?-brother_of(X,Y).
?-sister_of(X,Y).



