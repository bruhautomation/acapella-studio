\version "2.24.0"
\header { title = "Reader check" tagline = ##f }
\score {
  \new ChoirStaff <<
    \new Staff \with { instrumentName = "Soprano" } { \key d \major \time 4/4
      \new Voice = "s" { fis'4 e' d'2 | a'4 a' b' a' \bar "|." } }
    \new Lyrics \lyricsto "s" { Sing with me now all day long }
    \new Staff \with { instrumentName = "Bass" } { \clef bass \key d \major
      d2 a, | d2 d }
  >>
  \layout { }
}
