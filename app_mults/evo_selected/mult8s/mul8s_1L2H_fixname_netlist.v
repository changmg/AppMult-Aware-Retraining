/////////////////////////////////////////////////////////////
// Created by: Synopsys DC Ultra(TM) in wire load mode
// Version   : O-2018.06-SP1
// Date      : Fri Aug 15 21:20:49 2025
/////////////////////////////////////////////////////////////


module mult_8x8_seq ( clk, in, w, out );
  input [7:0] in;
  input [7:0] w;
  output [15:0] out;
  input clk;
  wire   n161, n162, n163, n164, n165, n166, n167, n168, n169, n170, n171,
         n172, n173, n174, n175, n176, n177, n178, n179, n180, n181, n182,
         n183, n184, n185, n186, n187, n188, \out[0] , n190, n191, n192, n193,
         n194, n195, n196, n197, n198, n199, n200, n201, n202, n203, n204,
         n205, n206, n207, n208, n209, n210, n211, n212, n213, n214, n215,
         n216, n217, n218, n219, n220, n221, n222, n223, n224, n225, n226,
         n227, n228, n229, n230, n231, n232, n233, n234, n235, n236, n237,
         n238, n239, n240, n241, n242, n243, n244, n245, n246, n247, n248,
         n249, n250, n251, n252, n253, n254, n255, n256, n257, n258, n259,
         n260, n261, n262, n263, n264, n265, n266, n267, n268, n269, n270,
         n271, n272, n273, n274, n275, n276, n277, n278, n279, n280, n281,
         n282, n283, n284, n285, n286, n287, n288, n289, n290, n291, n292,
         n293, n294, n295, n296, n297, n298, n299, n300, n301, n302, n303,
         n304, n305, n306, n307, n308, n309, n310, n311, n312, n313, n314,
         n315, n316, n317, n318, n319, n320, n321, n322, n323, n324, n325,
         n326, n327, n328, n329, n330, n331, n332, n333, n334, n335, n336,
         n337, n338, n339, n340, n341, n342, n343, n344, n345, n346, n347,
         n348, n349, n350, n351, n352, n353, n354, n355;
  wire   [7:0] in_reg;
  wire   [7:0] w_reg;
  assign out[1] = \out[0] ;
  assign out[0] = \out[0] ;

  DFFHQNx1_ASAP7_75t_R \in_reg_reg[7]  ( .D(n183), .CLK(clk), .QN(in_reg[7])
         );
  DFFHQNx1_ASAP7_75t_R \in_reg_reg[6]  ( .D(n182), .CLK(clk), .QN(in_reg[6])
         );
  DFFHQNx1_ASAP7_75t_R \in_reg_reg[5]  ( .D(n181), .CLK(clk), .QN(in_reg[5])
         );
  DFFHQNx1_ASAP7_75t_R \in_reg_reg[4]  ( .D(n180), .CLK(clk), .QN(in_reg[4])
         );
  DFFHQNx1_ASAP7_75t_R \in_reg_reg[3]  ( .D(n179), .CLK(clk), .QN(in_reg[3])
         );
  DFFHQNx1_ASAP7_75t_R \in_reg_reg[2]  ( .D(n178), .CLK(clk), .QN(in_reg[2])
         );
  DFFHQNx1_ASAP7_75t_R \in_reg_reg[1]  ( .D(n177), .CLK(clk), .QN(in_reg[1])
         );
  DFFHQNx1_ASAP7_75t_R \w_reg_reg[7]  ( .D(n176), .CLK(clk), .QN(w_reg[7]) );
  DFFHQNx1_ASAP7_75t_R \w_reg_reg[6]  ( .D(n175), .CLK(clk), .QN(w_reg[6]) );
  DFFHQNx1_ASAP7_75t_R \w_reg_reg[5]  ( .D(n174), .CLK(clk), .QN(w_reg[5]) );
  DFFHQNx1_ASAP7_75t_R \w_reg_reg[4]  ( .D(n173), .CLK(clk), .QN(w_reg[4]) );
  DFFHQNx1_ASAP7_75t_R \w_reg_reg[3]  ( .D(n172), .CLK(clk), .QN(w_reg[3]) );
  DFFHQNx1_ASAP7_75t_R \w_reg_reg[2]  ( .D(n171), .CLK(clk), .QN(w_reg[2]) );
  DFFHQNx1_ASAP7_75t_R \w_reg_reg[1]  ( .D(n170), .CLK(clk), .QN(w_reg[1]) );
  DFFHQNx1_ASAP7_75t_R \out_reg[15]  ( .D(n169), .CLK(clk), .QN(out[15]) );
  DFFHQNx1_ASAP7_75t_R \out_reg[14]  ( .D(n168), .CLK(clk), .QN(out[14]) );
  DFFHQNx1_ASAP7_75t_R \out_reg[13]  ( .D(n185), .CLK(clk), .QN(out[13]) );
  DFFHQNx1_ASAP7_75t_R \out_reg[12]  ( .D(n167), .CLK(clk), .QN(out[12]) );
  DFFHQNx1_ASAP7_75t_R \out_reg[11]  ( .D(n184), .CLK(clk), .QN(out[11]) );
  DFFHQNx1_ASAP7_75t_R \out_reg[10]  ( .D(n166), .CLK(clk), .QN(out[10]) );
  DFFHQNx1_ASAP7_75t_R \out_reg[9]  ( .D(n165), .CLK(clk), .QN(out[9]) );
  DFFHQNx1_ASAP7_75t_R \out_reg[8]  ( .D(n164), .CLK(clk), .QN(out[8]) );
  DFFHQNx1_ASAP7_75t_R \out_reg[7]  ( .D(n186), .CLK(clk), .QN(out[7]) );
  DFFHQNx1_ASAP7_75t_R \out_reg[6]  ( .D(n163), .CLK(clk), .QN(out[6]) );
  DFFHQNx1_ASAP7_75t_R \out_reg[5]  ( .D(n187), .CLK(clk), .QN(out[5]) );
  DFFHQNx1_ASAP7_75t_R \out_reg[4]  ( .D(n162), .CLK(clk), .QN(out[4]) );
  DFFHQNx1_ASAP7_75t_R \out_reg[3]  ( .D(n161), .CLK(clk), .QN(out[3]) );
  DFFHQNx1_ASAP7_75t_R \out_reg[2]  ( .D(n188), .CLK(clk), .QN(out[2]) );
  TIELOx1_ASAP7_75t_R U190 ( .L(\out[0] ) );
  OAI21xp33_ASAP7_75t_R U191 ( .A1(n226), .A2(n225), .B(n224), .Y(n270) );
  AOI22xp33_ASAP7_75t_R U192 ( .A1(in_reg[2]), .A2(w_reg[5]), .B1(w_reg[6]), 
        .B2(in_reg[1]), .Y(n191) );
  AOI21xp33_ASAP7_75t_R U193 ( .A1(in_reg[4]), .A2(n250), .B(n260), .Y(n267)
         );
  OAI21xp33_ASAP7_75t_R U194 ( .A1(n253), .A2(n259), .B(n260), .Y(n258) );
  AOI22xp33_ASAP7_75t_R U195 ( .A1(in_reg[2]), .A2(w_reg[3]), .B1(in_reg[1]), 
        .B2(w_reg[4]), .Y(n195) );
  AOI21xp33_ASAP7_75t_R U196 ( .A1(w_reg[7]), .A2(in_reg[6]), .B(n258), .Y(
        n249) );
  AOI22xp33_ASAP7_75t_R U197 ( .A1(n326), .A2(n325), .B1(n324), .B2(n323), .Y(
        n327) );
  INVxp33_ASAP7_75t_R U198 ( .A(in[7]), .Y(n183) );
  INVxp33_ASAP7_75t_R U199 ( .A(in[6]), .Y(n182) );
  INVxp33_ASAP7_75t_R U200 ( .A(in[5]), .Y(n181) );
  INVxp33_ASAP7_75t_R U201 ( .A(in[4]), .Y(n180) );
  INVxp33_ASAP7_75t_R U202 ( .A(in[3]), .Y(n179) );
  INVxp33_ASAP7_75t_R U203 ( .A(in[2]), .Y(n178) );
  INVxp33_ASAP7_75t_R U204 ( .A(in[1]), .Y(n177) );
  INVxp33_ASAP7_75t_R U205 ( .A(w[7]), .Y(n176) );
  INVxp33_ASAP7_75t_R U206 ( .A(w[6]), .Y(n175) );
  INVxp33_ASAP7_75t_R U207 ( .A(w[5]), .Y(n174) );
  INVxp33_ASAP7_75t_R U208 ( .A(w[4]), .Y(n173) );
  INVxp33_ASAP7_75t_R U209 ( .A(w[3]), .Y(n172) );
  INVxp33_ASAP7_75t_R U210 ( .A(w[2]), .Y(n171) );
  INVxp33_ASAP7_75t_R U211 ( .A(w[1]), .Y(n170) );
  NAND2xp33_ASAP7_75t_R U212 ( .A(in_reg[1]), .B(w_reg[1]), .Y(n188) );
  INVxp33_ASAP7_75t_R U213 ( .A(in_reg[2]), .Y(n255) );
  INVxp33_ASAP7_75t_R U214 ( .A(in_reg[1]), .Y(n252) );
  INVxp33_ASAP7_75t_R U215 ( .A(w_reg[2]), .Y(n197) );
  INVxp33_ASAP7_75t_R U216 ( .A(w_reg[1]), .Y(n239) );
  NOR4xp25_ASAP7_75t_R U217 ( .A(n255), .B(n252), .C(n197), .D(n239), .Y(n326)
         );
  INVxp33_ASAP7_75t_R U218 ( .A(n326), .Y(n323) );
  OAI22xp33_ASAP7_75t_R U219 ( .A1(n255), .A2(n239), .B1(n252), .B2(n197), .Y(
        n190) );
  NAND2xp33_ASAP7_75t_R U220 ( .A(n323), .B(n190), .Y(n161) );
  NAND2xp33_ASAP7_75t_R U221 ( .A(in_reg[5]), .B(w_reg[2]), .Y(n245) );
  INVxp33_ASAP7_75t_R U222 ( .A(n245), .Y(n205) );
  NAND4xp25_ASAP7_75t_R U223 ( .A(in_reg[2]), .B(w_reg[6]), .C(in_reg[1]), .D(
        w_reg[5]), .Y(n227) );
  INVxp33_ASAP7_75t_R U224 ( .A(n227), .Y(n215) );
  NOR2xp33_ASAP7_75t_R U225 ( .A(n215), .B(n191), .Y(n210) );
  AND2x2_ASAP7_75t_R U226 ( .A(in_reg[1]), .B(w_reg[5]), .Y(n192) );
  AND2x2_ASAP7_75t_R U227 ( .A(in_reg[2]), .B(w_reg[4]), .Y(n194) );
  NAND2xp33_ASAP7_75t_R U228 ( .A(n192), .B(n194), .Y(n211) );
  INVxp33_ASAP7_75t_R U229 ( .A(n211), .Y(n193) );
  NAND2xp33_ASAP7_75t_R U230 ( .A(in_reg[3]), .B(w_reg[4]), .Y(n213) );
  FAx1_ASAP7_75t_R U231 ( .A(n210), .B(n193), .CI(n213), .SN(n208) );
  A2O1A1Ixp33_ASAP7_75t_R U232 ( .A1(w_reg[5]), .A2(in_reg[1]), .B(n194), .C(
        n211), .Y(n200) );
  NAND2xp33_ASAP7_75t_R U233 ( .A(in_reg[3]), .B(w_reg[3]), .Y(n202) );
  NAND4xp25_ASAP7_75t_R U234 ( .A(in_reg[2]), .B(in_reg[1]), .C(w_reg[4]), .D(
        w_reg[3]), .Y(n201) );
  MAJIxp5_ASAP7_75t_R U235 ( .A(n200), .B(n202), .C(n201), .Y(n207) );
  NAND2xp33_ASAP7_75t_R U236 ( .A(in_reg[4]), .B(w_reg[3]), .Y(n206) );
  FAx1_ASAP7_75t_R U237 ( .A(n208), .B(n207), .CI(n206), .SN(n246) );
  INVxp33_ASAP7_75t_R U238 ( .A(n201), .Y(n196) );
  NOR2xp33_ASAP7_75t_R U239 ( .A(n196), .B(n195), .Y(n237) );
  INVxp33_ASAP7_75t_R U240 ( .A(n237), .Y(n199) );
  NAND2xp33_ASAP7_75t_R U241 ( .A(in_reg[3]), .B(w_reg[2]), .Y(n235) );
  AND2x2_ASAP7_75t_R U242 ( .A(in_reg[1]), .B(w_reg[3]), .Y(n198) );
  NOR2xp33_ASAP7_75t_R U243 ( .A(n255), .B(n197), .Y(n238) );
  NAND2xp33_ASAP7_75t_R U244 ( .A(n198), .B(n238), .Y(n325) );
  MAJIxp5_ASAP7_75t_R U245 ( .A(n199), .B(n235), .C(n325), .Y(n242) );
  INVxp33_ASAP7_75t_R U246 ( .A(n242), .Y(n204) );
  NAND2xp33_ASAP7_75t_R U247 ( .A(in_reg[4]), .B(w_reg[2]), .Y(n241) );
  INVxp33_ASAP7_75t_R U248 ( .A(n200), .Y(n203) );
  FAx1_ASAP7_75t_R U249 ( .A(n203), .B(n202), .CI(n201), .SN(n240) );
  MAJIxp5_ASAP7_75t_R U250 ( .A(n204), .B(n241), .C(n240), .Y(n244) );
  MAJIxp5_ASAP7_75t_R U251 ( .A(n205), .B(n246), .C(n244), .Y(n231) );
  NAND2xp33_ASAP7_75t_R U252 ( .A(in_reg[6]), .B(w_reg[2]), .Y(n233) );
  INVxp33_ASAP7_75t_R U253 ( .A(n206), .Y(n209) );
  MAJIxp5_ASAP7_75t_R U254 ( .A(n209), .B(n208), .C(n207), .Y(n217) );
  INVxp33_ASAP7_75t_R U255 ( .A(n217), .Y(n216) );
  NAND2xp33_ASAP7_75t_R U256 ( .A(in_reg[5]), .B(w_reg[3]), .Y(n219) );
  NAND2xp33_ASAP7_75t_R U257 ( .A(in_reg[4]), .B(w_reg[4]), .Y(n222) );
  INVxp33_ASAP7_75t_R U258 ( .A(n210), .Y(n212) );
  MAJIxp5_ASAP7_75t_R U259 ( .A(n213), .B(n212), .C(n211), .Y(n220) );
  NAND2xp33_ASAP7_75t_R U260 ( .A(in_reg[2]), .B(w_reg[6]), .Y(n214) );
  INVxp33_ASAP7_75t_R U261 ( .A(n214), .Y(n251) );
  INVxp33_ASAP7_75t_R U262 ( .A(w_reg[7]), .Y(n253) );
  AOI322xp5_ASAP7_75t_R U263 ( .A1(n251), .A2(w_reg[7]), .A3(in_reg[1]), .B1(
        n214), .B2(n252), .C1(n253), .C2(n214), .Y(n229) );
  NAND2xp33_ASAP7_75t_R U264 ( .A(in_reg[3]), .B(w_reg[5]), .Y(n228) );
  FAx1_ASAP7_75t_R U265 ( .A(n229), .B(n215), .CI(n228), .SN(n221) );
  FAx1_ASAP7_75t_R U266 ( .A(n222), .B(n220), .CI(n221), .SN(n218) );
  FAx1_ASAP7_75t_R U267 ( .A(n216), .B(n219), .CI(n218), .SN(n232) );
  MAJIxp5_ASAP7_75t_R U268 ( .A(n231), .B(n233), .C(n232), .Y(n313) );
  NAND2xp33_ASAP7_75t_R U269 ( .A(in_reg[7]), .B(w_reg[2]), .Y(n312) );
  MAJIxp5_ASAP7_75t_R U270 ( .A(n219), .B(n218), .C(n217), .Y(n295) );
  NAND2xp33_ASAP7_75t_R U271 ( .A(in_reg[6]), .B(w_reg[3]), .Y(n298) );
  INVxp33_ASAP7_75t_R U272 ( .A(n220), .Y(n223) );
  MAJIxp5_ASAP7_75t_R U273 ( .A(n223), .B(n222), .C(n221), .Y(n286) );
  NAND2xp33_ASAP7_75t_R U274 ( .A(in_reg[5]), .B(w_reg[4]), .Y(n284) );
  NAND2xp33_ASAP7_75t_R U275 ( .A(in_reg[4]), .B(w_reg[5]), .Y(n268) );
  AOI31xp33_ASAP7_75t_R U276 ( .A1(w_reg[7]), .A2(w_reg[6]), .A3(n252), .B(
        n255), .Y(n226) );
  NAND2xp33_ASAP7_75t_R U277 ( .A(in_reg[3]), .B(w_reg[6]), .Y(n225) );
  OAI211xp5_ASAP7_75t_R U278 ( .A1(w_reg[7]), .A2(w_reg[6]), .B(n226), .C(n225), .Y(n224) );
  MAJIxp5_ASAP7_75t_R U279 ( .A(n229), .B(n228), .C(n227), .Y(n269) );
  FAx1_ASAP7_75t_R U280 ( .A(n268), .B(n270), .CI(n269), .SN(n285) );
  FAx1_ASAP7_75t_R U281 ( .A(n286), .B(n284), .CI(n285), .SN(n230) );
  INVxp33_ASAP7_75t_R U282 ( .A(n230), .Y(n297) );
  FAx1_ASAP7_75t_R U283 ( .A(n295), .B(n298), .CI(n297), .SN(n311) );
  FAx1_ASAP7_75t_R U284 ( .A(n313), .B(n312), .CI(n311), .SN(n248) );
  AND2x2_ASAP7_75t_R U285 ( .A(in_reg[7]), .B(w_reg[1]), .Y(n351) );
  INVxp33_ASAP7_75t_R U286 ( .A(n231), .Y(n234) );
  FAx1_ASAP7_75t_R U287 ( .A(n234), .B(n233), .CI(n232), .SN(n349) );
  AND2x2_ASAP7_75t_R U288 ( .A(in_reg[6]), .B(w_reg[1]), .Y(n334) );
  INVxp33_ASAP7_75t_R U289 ( .A(n325), .Y(n236) );
  FAx1_ASAP7_75t_R U290 ( .A(n237), .B(n236), .CI(n235), .SN(n331) );
  AND2x2_ASAP7_75t_R U291 ( .A(in_reg[4]), .B(w_reg[1]), .Y(n330) );
  NAND2xp33_ASAP7_75t_R U292 ( .A(in_reg[3]), .B(w_reg[1]), .Y(n328) );
  A2O1A1Ixp33_ASAP7_75t_R U293 ( .A1(w_reg[3]), .A2(in_reg[1]), .B(n238), .C(
        n325), .Y(n324) );
  MAJIxp5_ASAP7_75t_R U294 ( .A(n323), .B(n328), .C(n324), .Y(n329) );
  MAJIxp5_ASAP7_75t_R U295 ( .A(n331), .B(n330), .C(n329), .Y(n354) );
  INVxp33_ASAP7_75t_R U296 ( .A(in_reg[5]), .Y(n259) );
  NOR2xp33_ASAP7_75t_R U297 ( .A(n259), .B(n239), .Y(n355) );
  INVxp33_ASAP7_75t_R U298 ( .A(n355), .Y(n243) );
  FAx1_ASAP7_75t_R U299 ( .A(n242), .B(n241), .CI(n240), .SN(n353) );
  MAJIxp5_ASAP7_75t_R U300 ( .A(n354), .B(n243), .C(n353), .Y(n333) );
  FAx1_ASAP7_75t_R U301 ( .A(n246), .B(n245), .CI(n244), .SN(n332) );
  MAJIxp5_ASAP7_75t_R U302 ( .A(n334), .B(n333), .C(n332), .Y(n350) );
  MAJIxp5_ASAP7_75t_R U303 ( .A(n351), .B(n349), .C(n350), .Y(n247) );
  NAND2xp33_ASAP7_75t_R U304 ( .A(n248), .B(n247), .Y(n345) );
  OAI21xp33_ASAP7_75t_R U305 ( .A1(n248), .A2(n247), .B(n345), .Y(n165) );
  OAI31xp33_ASAP7_75t_R U306 ( .A1(in_reg[2]), .A2(in_reg[4]), .A3(in_reg[3]), 
        .B(w_reg[7]), .Y(n260) );
  NAND3xp33_ASAP7_75t_R U307 ( .A(in_reg[7]), .B(w_reg[7]), .C(n249), .Y(n319)
         );
  OA21x2_ASAP7_75t_R U308 ( .A1(in_reg[7]), .A2(n249), .B(n319), .Y(n322) );
  NAND2xp33_ASAP7_75t_R U309 ( .A(in_reg[7]), .B(w_reg[6]), .Y(n262) );
  INVxp33_ASAP7_75t_R U310 ( .A(n262), .Y(n318) );
  AOI21xp33_ASAP7_75t_R U311 ( .A1(in_reg[6]), .A2(n258), .B(n249), .Y(n264)
         );
  INVxp33_ASAP7_75t_R U312 ( .A(n264), .Y(n317) );
  NAND2xp33_ASAP7_75t_R U313 ( .A(in_reg[5]), .B(w_reg[6]), .Y(n265) );
  INVxp33_ASAP7_75t_R U314 ( .A(n265), .Y(n257) );
  INVxp33_ASAP7_75t_R U315 ( .A(in_reg[3]), .Y(n254) );
  NAND2xp33_ASAP7_75t_R U316 ( .A(n254), .B(n255), .Y(n250) );
  A2O1A1Ixp33_ASAP7_75t_R U317 ( .A1(w_reg[7]), .A2(n252), .B(in_reg[3]), .C(
        n251), .Y(n273) );
  AOI221xp5_ASAP7_75t_R U318 ( .A1(n255), .A2(n254), .B1(in_reg[2]), .B2(
        in_reg[3]), .C(n253), .Y(n274) );
  INVxp33_ASAP7_75t_R U319 ( .A(n274), .Y(n256) );
  NAND2xp33_ASAP7_75t_R U320 ( .A(in_reg[4]), .B(w_reg[6]), .Y(n272) );
  MAJIxp5_ASAP7_75t_R U321 ( .A(n273), .B(n256), .C(n272), .Y(n266) );
  MAJIxp5_ASAP7_75t_R U322 ( .A(n257), .B(n267), .C(n266), .Y(n278) );
  OAI21xp33_ASAP7_75t_R U323 ( .A1(n260), .A2(n259), .B(n258), .Y(n276) );
  NAND2xp33_ASAP7_75t_R U324 ( .A(in_reg[6]), .B(w_reg[6]), .Y(n277) );
  MAJIxp5_ASAP7_75t_R U325 ( .A(n278), .B(n276), .C(n277), .Y(n261) );
  NOR2xp33_ASAP7_75t_R U326 ( .A(n264), .B(n261), .Y(n316) );
  INVxp33_ASAP7_75t_R U327 ( .A(n261), .Y(n263) );
  FAx1_ASAP7_75t_R U328 ( .A(n264), .B(n263), .CI(n262), .SN(n337) );
  NAND2xp33_ASAP7_75t_R U329 ( .A(in_reg[7]), .B(w_reg[5]), .Y(n292) );
  FAx1_ASAP7_75t_R U330 ( .A(n267), .B(n266), .CI(n265), .SN(n283) );
  NAND2xp33_ASAP7_75t_R U331 ( .A(in_reg[6]), .B(w_reg[5]), .Y(n281) );
  INVxp33_ASAP7_75t_R U332 ( .A(n281), .Y(n275) );
  INVxp33_ASAP7_75t_R U333 ( .A(n268), .Y(n271) );
  MAJIxp5_ASAP7_75t_R U334 ( .A(n271), .B(n270), .C(n269), .Y(n291) );
  NAND2xp33_ASAP7_75t_R U335 ( .A(in_reg[5]), .B(w_reg[5]), .Y(n289) );
  FAx1_ASAP7_75t_R U336 ( .A(n274), .B(n273), .CI(n272), .SN(n288) );
  MAJIxp5_ASAP7_75t_R U337 ( .A(n291), .B(n289), .C(n288), .Y(n282) );
  MAJx2_ASAP7_75t_R U338 ( .A(n283), .B(n275), .C(n282), .Y(n294) );
  INVxp33_ASAP7_75t_R U339 ( .A(n276), .Y(n279) );
  FAx1_ASAP7_75t_R U340 ( .A(n279), .B(n278), .CI(n277), .SN(n280) );
  INVxp33_ASAP7_75t_R U341 ( .A(n280), .Y(n293) );
  MAJx2_ASAP7_75t_R U342 ( .A(n292), .B(n294), .C(n293), .Y(n336) );
  FAx1_ASAP7_75t_R U343 ( .A(n283), .B(n282), .CI(n281), .SN(n304) );
  NAND2xp33_ASAP7_75t_R U344 ( .A(in_reg[7]), .B(w_reg[4]), .Y(n307) );
  INVxp33_ASAP7_75t_R U345 ( .A(n284), .Y(n287) );
  MAJIxp5_ASAP7_75t_R U346 ( .A(n287), .B(n286), .C(n285), .Y(n299) );
  INVxp33_ASAP7_75t_R U347 ( .A(n288), .Y(n290) );
  FAx1_ASAP7_75t_R U348 ( .A(n291), .B(n290), .CI(n289), .SN(n302) );
  NAND2xp33_ASAP7_75t_R U349 ( .A(in_reg[6]), .B(w_reg[4]), .Y(n301) );
  MAJIxp5_ASAP7_75t_R U350 ( .A(n299), .B(n302), .C(n301), .Y(n305) );
  MAJIxp5_ASAP7_75t_R U351 ( .A(n304), .B(n307), .C(n305), .Y(n341) );
  FAx1_ASAP7_75t_R U352 ( .A(n294), .B(n293), .CI(n292), .SN(n343) );
  INVxp33_ASAP7_75t_R U353 ( .A(n295), .Y(n296) );
  MAJIxp5_ASAP7_75t_R U354 ( .A(n298), .B(n297), .C(n296), .Y(n310) );
  NAND2xp33_ASAP7_75t_R U355 ( .A(in_reg[7]), .B(w_reg[3]), .Y(n309) );
  INVxp33_ASAP7_75t_R U356 ( .A(n299), .Y(n300) );
  FAx1_ASAP7_75t_R U357 ( .A(n302), .B(n301), .CI(n300), .SN(n303) );
  INVxp33_ASAP7_75t_R U358 ( .A(n303), .Y(n308) );
  MAJx2_ASAP7_75t_R U359 ( .A(n310), .B(n309), .C(n308), .Y(n340) );
  INVxp33_ASAP7_75t_R U360 ( .A(n304), .Y(n306) );
  FAx1_ASAP7_75t_R U361 ( .A(n307), .B(n306), .CI(n305), .SN(n339) );
  FAx1_ASAP7_75t_R U362 ( .A(n310), .B(n309), .CI(n308), .SN(n347) );
  INVxp33_ASAP7_75t_R U363 ( .A(n311), .Y(n314) );
  MAJIxp5_ASAP7_75t_R U364 ( .A(n314), .B(n313), .C(n312), .Y(n346) );
  MAJIxp5_ASAP7_75t_R U365 ( .A(n347), .B(n345), .C(n346), .Y(n338) );
  MAJIxp5_ASAP7_75t_R U366 ( .A(n340), .B(n339), .C(n338), .Y(n342) );
  MAJIxp5_ASAP7_75t_R U367 ( .A(n341), .B(n343), .C(n342), .Y(n335) );
  MAJIxp5_ASAP7_75t_R U368 ( .A(n337), .B(n336), .C(n335), .Y(n315) );
  A2O1A1Ixp33_ASAP7_75t_R U369 ( .A1(n318), .A2(n317), .B(n316), .C(n315), .Y(
        n321) );
  NAND2xp33_ASAP7_75t_R U370 ( .A(n322), .B(n321), .Y(n320) );
  NAND2xp33_ASAP7_75t_R U371 ( .A(n319), .B(n320), .Y(n169) );
  OAI21xp33_ASAP7_75t_R U372 ( .A1(n322), .A2(n321), .B(n320), .Y(n168) );
  XOR2xp5_ASAP7_75t_R U373 ( .A(n328), .B(n327), .Y(n162) );
  FAx1_ASAP7_75t_R U374 ( .A(n331), .B(n330), .CI(n329), .SN(n187) );
  FAx1_ASAP7_75t_R U375 ( .A(n334), .B(n333), .CI(n332), .SN(n186) );
  FAx1_ASAP7_75t_R U376 ( .A(n337), .B(n336), .CI(n335), .SN(n185) );
  FAx1_ASAP7_75t_R U377 ( .A(n340), .B(n339), .CI(n338), .SN(n184) );
  INVxp33_ASAP7_75t_R U378 ( .A(n341), .Y(n344) );
  FAx1_ASAP7_75t_R U379 ( .A(n344), .B(n343), .CI(n342), .SN(n167) );
  INVxp33_ASAP7_75t_R U380 ( .A(n345), .Y(n348) );
  FAx1_ASAP7_75t_R U381 ( .A(n348), .B(n347), .CI(n346), .SN(n166) );
  INVxp33_ASAP7_75t_R U382 ( .A(n349), .Y(n352) );
  FAx1_ASAP7_75t_R U383 ( .A(n352), .B(n351), .CI(n350), .SN(n164) );
  FAx1_ASAP7_75t_R U384 ( .A(n355), .B(n354), .CI(n353), .SN(n163) );
endmodule

