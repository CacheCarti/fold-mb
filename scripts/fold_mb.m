(* ::Package:: *)
(* fold_mb.m -- Zero-Friction Mathematica Drop-In Bridge for fold-mb *)
(* Usage:                                                            *)
(*   << "scripts/fold_mb.m"                                          *)
(*   FoldNBC[expr, {c2, c3, c4, c5}]                                 *)

BeginPackage["FoldMB`"];

FoldNBC::usage = "FoldNBC[expr, vars] computes the canonical Groebner-free NBC partial-fraction decomposition of rational expression expr in variables vars via fold-mb.";

Begin["`Private`"];

FoldNBC[expr_, vars_List, pythonExe_String:"python"] := Module[
  {tog, num, den, fl, constF, linFacs, densList, powsList, jsonStr, tmpFile, res, outStr},
  tog = Together[expr];
  num = Expand[Numerator[tog]];
  den = FactorList[Denominator[tog]];
  constF = Times @@ (Power @@@ Select[den, FreeQ[#[[1]], Alternatives @@ vars] &]);
  linFacs = Select[den, !FreeQ[#[[1]], Alternatives @@ vars] &];
  If[Length[linFacs] == 0, Return[tog]];
  densList = (#[[1]] &) /@ linFacs;
  powsList = (#[[2]] &) /@ linFacs;
  jsonStr = ExportString[
    <|
      "num" -> ToString[InputForm[Expand[num / constF]]],
      "denoms" -> (ToString[InputForm[#]] & /@ densList),
      "powers" -> powsList,
      "vars" -> (ToString /@ vars)
    |>,
    "JSON"
  ];
  tmpFile = CreateTemporary[];
  Export[tmpFile, jsonStr, "Text"];
  res = RunProcess[{pythonExe, "-m", "fold_mb.cli", "pfd", "--file", tmpFile, "--fmt", "mathematica"}];
  DeleteFile[tmpFile];
  If[res["ExitCode"] =!= 0,
    Message[FoldNBC::err, res["StandardError"]];
    Return[$Failed]
  ];
  outStr = StringTrim[res["StandardOutput"]];
  ToExpression[outStr]
];

FoldNBC::err = "fold-mb failed: `1`";

End[];
EndPackage[];
