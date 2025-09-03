/////////////////////////////////////////////////////////////
// Created by: Synopsys DC Ultra(TM) in wire load mode
// Version   : O-2018.06-SP1
// Date      : Mon Sep  1 20:49:54 2025
/////////////////////////////////////////////////////////////


module mult_8x8_seq ( clk, in, w, out );
  input [7:0] in;
  input [7:0] w;
  output [15:0] out;
  input clk;
  wire   n155, n156, n157, n158, n159, n160, n161, n162, n163, n164, n165,
         n166, n167, n168, n169, n170, n171, n172, n173, n174, n175, n176,
         n177, n178, \out[4] , \out[0] , n181, n182, n183, n184, n185, n186,
         n187, n188, n189, n190, n191, n192, n193, n194, n195, n196, n197,
         n198, n199, n200, n201, n202, n203, n204, n205, n206, n207, n208,
         n209, n210, n211, n212, n213, n214, n215, n216, n217, n218, n219,
         n220, n221, n222, n223, n224, n225, n226, n227, n228, n229, n230,
         n231, n232, n233, n234, n235, n236, n237, n238, n239, n240, n241,
         n242, n243, n244, n245, n246, n247, n248, n249, n250, n251, n252,
         n253, n254, n255, n256, n257, n258, n259, n260, n261, n262, n263,
         n264, n265, n266, n267, n268, n269, n270, n271, n272, n273, n274,
         n275, n276, n277, n278, n279, n280, n281, n282, n283, n284, n285,
         n286, n287, n288, n289, n290, n291, n292, n293, n294, n295, n296,
         n297, n298, n299, n300, n301, n302, n303, n304, n305, n306, n307,
         n308, n309, n310, n311, n312, n313, n314, n315, n316, n317, n318,
         n319, n320, n321, n322, n323, n324, n325, n326, n327;
  wire   [7:0] in_reg;
  wire   [7:0] w_reg;
  assign out[7] = \out[4] ;
  assign out[6] = \out[4] ;
  assign out[5] = \out[4] ;
  assign out[4] = \out[4] ;
  assign out[3] = \out[0] ;
  assign out[2] = \out[0] ;
  assign out[1] = \out[0] ;
  assign out[0] = \out[0] ;

  DFFHQNx1_ASAP7_75t_R \in_reg_reg[6]  ( .D(n171), .CLK(clk), .QN(in_reg[6])
         );
  DFFHQNx1_ASAP7_75t_R \in_reg_reg[5]  ( .D(n170), .CLK(clk), .QN(in_reg[5])
         );
  DFFHQNx1_ASAP7_75t_R \in_reg_reg[4]  ( .D(n169), .CLK(clk), .QN(in_reg[4])
         );
  DFFHQNx1_ASAP7_75t_R \in_reg_reg[3]  ( .D(n168), .CLK(clk), .QN(in_reg[3])
         );
  DFFHQNx1_ASAP7_75t_R \in_reg_reg[2]  ( .D(n167), .CLK(clk), .QN(in_reg[2])
         );
  DFFHQNx1_ASAP7_75t_R \in_reg_reg[1]  ( .D(n166), .CLK(clk), .QN(in_reg[1])
         );
  DFFHQNx1_ASAP7_75t_R \in_reg_reg[0]  ( .D(n165), .CLK(clk), .QN(in_reg[0])
         );
  DFFHQNx1_ASAP7_75t_R \w_reg_reg[6]  ( .D(n163), .CLK(clk), .QN(w_reg[6]) );
  DFFHQNx1_ASAP7_75t_R \w_reg_reg[4]  ( .D(n161), .CLK(clk), .QN(w_reg[4]) );
  DFFHQNx1_ASAP7_75t_R \w_reg_reg[3]  ( .D(n160), .CLK(clk), .QN(w_reg[3]) );
  DFFHQNx1_ASAP7_75t_R \w_reg_reg[2]  ( .D(n159), .CLK(clk), .QN(w_reg[2]) );
  DFFHQNx1_ASAP7_75t_R \w_reg_reg[1]  ( .D(n158), .CLK(clk), .QN(w_reg[1]) );
  DFFHQNx1_ASAP7_75t_R \w_reg_reg[0]  ( .D(n157), .CLK(clk), .QN(w_reg[0]) );
  DFFHQNx1_ASAP7_75t_R \out_reg[15]  ( .D(n156), .CLK(clk), .QN(out[15]) );
  DFFHQNx1_ASAP7_75t_R \out_reg[14]  ( .D(n178), .CLK(clk), .QN(out[14]) );
  DFFHQNx1_ASAP7_75t_R \out_reg[13]  ( .D(n177), .CLK(clk), .QN(out[13]) );
  DFFHQNx1_ASAP7_75t_R \out_reg[12]  ( .D(n176), .CLK(clk), .QN(out[12]) );
  DFFHQNx1_ASAP7_75t_R \out_reg[11]  ( .D(n175), .CLK(clk), .QN(out[11]) );
  DFFHQNx1_ASAP7_75t_R \out_reg[10]  ( .D(n155), .CLK(clk), .QN(out[10]) );
  DFFHQNx1_ASAP7_75t_R \out_reg[9]  ( .D(n174), .CLK(clk), .QN(out[9]) );
  DFFHQNx1_ASAP7_75t_R \out_reg[8]  ( .D(n173), .CLK(clk), .QN(out[8]) );
  DFFHQNx1_ASAP7_75t_R \in_reg_reg[7]  ( .D(n172), .CLK(clk), .QN(in_reg[7])
         );
  DFFHQNx1_ASAP7_75t_R \w_reg_reg[7]  ( .D(n164), .CLK(clk), .QN(w_reg[7]) );
  DFFHQNx1_ASAP7_75t_R \w_reg_reg[5]  ( .D(n162), .CLK(clk), .QN(w_reg[5]) );
  TIEHIx1_ASAP7_75t_R U183 ( .H(\out[4] ) );
  TIELOx1_ASAP7_75t_R U184 ( .L(\out[0] ) );
  AOI22xp33_ASAP7_75t_R U185 ( .A1(w_reg[6]), .A2(in_reg[3]), .B1(w_reg[7]), 
        .B2(in_reg[2]), .Y(n227) );
  AOI22xp33_ASAP7_75t_R U186 ( .A1(in_reg[4]), .A2(w_reg[6]), .B1(in_reg[3]), 
        .B2(w_reg[7]), .Y(n223) );
  AOI21xp33_ASAP7_75t_R U187 ( .A1(in_reg[3]), .A2(n220), .B(n223), .Y(n232)
         );
  AOI21xp33_ASAP7_75t_R U188 ( .A1(in_reg[1]), .A2(n199), .B(n191), .Y(n193)
         );
  AOI21xp33_ASAP7_75t_R U189 ( .A1(in_reg[4]), .A2(w_reg[5]), .B(n225), .Y(
        n226) );
  AOI21xp33_ASAP7_75t_R U190 ( .A1(in_reg[3]), .A2(n199), .B(n227), .Y(n224)
         );
  AOI21xp33_ASAP7_75t_R U191 ( .A1(w_reg[7]), .A2(in_reg[1]), .B(n181), .Y(
        n191) );
  AOI22xp33_ASAP7_75t_R U192 ( .A1(w_reg[3]), .A2(in_reg[5]), .B1(in_reg[4]), 
        .B2(w_reg[4]), .Y(n195) );
  AOI22xp33_ASAP7_75t_R U193 ( .A1(in_reg[4]), .A2(w_reg[7]), .B1(w_reg[6]), 
        .B2(in_reg[5]), .Y(n219) );
  AOI21xp33_ASAP7_75t_R U194 ( .A1(in_reg[5]), .A2(n220), .B(n219), .Y(n238)
         );
  AOI21xp33_ASAP7_75t_R U195 ( .A1(w_reg[5]), .A2(in_reg[5]), .B(n221), .Y(
        n222) );
  OAI21xp33_ASAP7_75t_R U196 ( .A1(n242), .A2(n240), .B(n241), .Y(n239) );
  AOI21xp33_ASAP7_75t_R U197 ( .A1(in_reg[6]), .A2(w_reg[5]), .B(n217), .Y(
        n218) );
  AOI22xp33_ASAP7_75t_R U198 ( .A1(in_reg[6]), .A2(w_reg[6]), .B1(w_reg[7]), 
        .B2(in_reg[5]), .Y(n214) );
  AOI22xp33_ASAP7_75t_R U199 ( .A1(in_reg[6]), .A2(w_reg[1]), .B1(in_reg[7]), 
        .B2(w_reg[0]), .Y(n188) );
  AOI22xp33_ASAP7_75t_R U200 ( .A1(w_reg[3]), .A2(in_reg[4]), .B1(in_reg[3]), 
        .B2(w_reg[4]), .Y(n187) );
  OAI21xp33_ASAP7_75t_R U201 ( .A1(n184), .A2(n186), .B(n283), .Y(n207) );
  AOI22xp33_ASAP7_75t_R U202 ( .A1(in_reg[6]), .A2(w_reg[7]), .B1(w_reg[6]), 
        .B2(in_reg[7]), .Y(n255) );
  OAI21xp33_ASAP7_75t_R U203 ( .A1(n190), .A2(n189), .B(n210), .Y(n173) );
  OAI21xp33_ASAP7_75t_R U204 ( .A1(n213), .A2(n212), .B(n326), .Y(n174) );
  INVxp33_ASAP7_75t_R U205 ( .A(w[5]), .Y(n162) );
  INVxp33_ASAP7_75t_R U206 ( .A(w[7]), .Y(n164) );
  INVxp33_ASAP7_75t_R U207 ( .A(in[7]), .Y(n172) );
  INVxp33_ASAP7_75t_R U208 ( .A(w[2]), .Y(n159) );
  INVxp33_ASAP7_75t_R U209 ( .A(w[3]), .Y(n160) );
  INVxp33_ASAP7_75t_R U210 ( .A(w[4]), .Y(n161) );
  INVxp33_ASAP7_75t_R U211 ( .A(w[6]), .Y(n163) );
  INVxp33_ASAP7_75t_R U212 ( .A(in[0]), .Y(n165) );
  INVxp33_ASAP7_75t_R U213 ( .A(in[1]), .Y(n166) );
  INVxp33_ASAP7_75t_R U214 ( .A(in[2]), .Y(n167) );
  INVxp33_ASAP7_75t_R U215 ( .A(in[6]), .Y(n171) );
  INVxp33_ASAP7_75t_R U216 ( .A(w[0]), .Y(n157) );
  INVxp33_ASAP7_75t_R U217 ( .A(w[1]), .Y(n158) );
  INVxp33_ASAP7_75t_R U218 ( .A(in[4]), .Y(n169) );
  INVxp33_ASAP7_75t_R U219 ( .A(in[5]), .Y(n170) );
  INVxp33_ASAP7_75t_R U220 ( .A(in[3]), .Y(n168) );
  AND3x1_ASAP7_75t_R U221 ( .A(w_reg[6]), .B(w_reg[7]), .C(in_reg[2]), .Y(n199) );
  AND2x2_ASAP7_75t_R U222 ( .A(w_reg[6]), .B(in_reg[2]), .Y(n181) );
  NAND2xp33_ASAP7_75t_R U223 ( .A(in_reg[3]), .B(w_reg[5]), .Y(n192) );
  HAxp5_ASAP7_75t_R U224 ( .A(n193), .B(n192), .SN(n204) );
  INVxp33_ASAP7_75t_R U225 ( .A(n204), .Y(n183) );
  NAND3xp33_ASAP7_75t_R U226 ( .A(w_reg[2]), .B(n195), .C(in_reg[6]), .Y(n182)
         );
  A2O1A1Ixp33_ASAP7_75t_R U227 ( .A1(w_reg[2]), .A2(in_reg[6]), .B(n195), .C(
        n182), .Y(n205) );
  HAxp5_ASAP7_75t_R U228 ( .A(n183), .B(n205), .SN(n209) );
  AND2x2_ASAP7_75t_R U229 ( .A(in_reg[7]), .B(w_reg[1]), .Y(n184) );
  NOR2xp33_ASAP7_75t_R U230 ( .A(n187), .B(n188), .Y(n186) );
  NAND3xp33_ASAP7_75t_R U231 ( .A(in_reg[7]), .B(w_reg[1]), .C(n186), .Y(n283)
         );
  HAxp5_ASAP7_75t_R U232 ( .A(n209), .B(n207), .SN(n190) );
  AOI222xp33_ASAP7_75t_R U233 ( .A1(in_reg[2]), .A2(w_reg[5]), .B1(in_reg[0]), 
        .B2(w_reg[7]), .C1(w_reg[6]), .C2(in_reg[1]), .Y(n185) );
  AOI211xp5_ASAP7_75t_R U234 ( .A1(n188), .A2(n187), .B(n186), .C(n185), .Y(
        n189) );
  NAND2xp33_ASAP7_75t_R U235 ( .A(n190), .B(n189), .Y(n210) );
  INVxp33_ASAP7_75t_R U236 ( .A(n191), .Y(n198) );
  NAND2xp33_ASAP7_75t_R U237 ( .A(n193), .B(n192), .Y(n197) );
  NAND2xp33_ASAP7_75t_R U238 ( .A(in_reg[6]), .B(w_reg[2]), .Y(n194) );
  NOR2xp33_ASAP7_75t_R U239 ( .A(n195), .B(n194), .Y(n196) );
  AO21x1_ASAP7_75t_R U240 ( .A1(n198), .A2(n197), .B(n196), .Y(n258) );
  NAND3xp33_ASAP7_75t_R U241 ( .A(w_reg[5]), .B(n224), .C(in_reg[4]), .Y(n200)
         );
  A2O1A1Ixp33_ASAP7_75t_R U242 ( .A1(w_reg[5]), .A2(in_reg[4]), .B(n224), .C(
        n200), .Y(n201) );
  INVxp33_ASAP7_75t_R U243 ( .A(n201), .Y(n259) );
  NAND2xp33_ASAP7_75t_R U244 ( .A(n258), .B(n259), .Y(n202) );
  OAI211xp5_ASAP7_75t_R U245 ( .A1(n258), .A2(n259), .B(n283), .C(n202), .Y(
        n285) );
  INVxp33_ASAP7_75t_R U246 ( .A(n285), .Y(n206) );
  NAND2xp33_ASAP7_75t_R U247 ( .A(w_reg[3]), .B(in_reg[6]), .Y(n230) );
  INVxp33_ASAP7_75t_R U248 ( .A(n230), .Y(n242) );
  NAND2xp33_ASAP7_75t_R U249 ( .A(in_reg[5]), .B(w_reg[4]), .Y(n229) );
  NAND2xp33_ASAP7_75t_R U250 ( .A(in_reg[7]), .B(w_reg[2]), .Y(n228) );
  FAx1_ASAP7_75t_R U251 ( .A(n242), .B(n229), .CI(n228), .SN(n203) );
  INVxp33_ASAP7_75t_R U252 ( .A(n203), .Y(n276) );
  AND2x2_ASAP7_75t_R U253 ( .A(n205), .B(n204), .Y(n275) );
  HAxp5_ASAP7_75t_R U254 ( .A(n276), .B(n275), .SN(n284) );
  HAxp5_ASAP7_75t_R U255 ( .A(n206), .B(n284), .SN(n213) );
  INVxp33_ASAP7_75t_R U256 ( .A(n207), .Y(n208) );
  NAND2xp33_ASAP7_75t_R U257 ( .A(n209), .B(n208), .Y(n211) );
  NAND2xp33_ASAP7_75t_R U258 ( .A(n211), .B(n210), .Y(n212) );
  NAND2xp33_ASAP7_75t_R U259 ( .A(n213), .B(n212), .Y(n326) );
  NAND2xp33_ASAP7_75t_R U260 ( .A(in_reg[6]), .B(w_reg[6]), .Y(n307) );
  INVxp33_ASAP7_75t_R U261 ( .A(n307), .Y(n321) );
  AOI31xp33_ASAP7_75t_R U262 ( .A1(in_reg[5]), .A2(w_reg[7]), .A3(n321), .B(
        n214), .Y(n216) );
  NAND3xp33_ASAP7_75t_R U263 ( .A(in_reg[7]), .B(n216), .C(w_reg[5]), .Y(n215)
         );
  A2O1A1Ixp33_ASAP7_75t_R U264 ( .A1(in_reg[7]), .A2(w_reg[5]), .B(n216), .C(
        n215), .Y(n249) );
  AND3x1_ASAP7_75t_R U265 ( .A(in_reg[4]), .B(w_reg[6]), .C(w_reg[7]), .Y(n220) );
  INVxp33_ASAP7_75t_R U266 ( .A(n238), .Y(n217) );
  NOR2xp33_ASAP7_75t_R U267 ( .A(n219), .B(n218), .Y(n247) );
  HAxp5_ASAP7_75t_R U268 ( .A(n249), .B(n247), .SN(n250) );
  INVxp33_ASAP7_75t_R U269 ( .A(n232), .Y(n221) );
  NOR2xp33_ASAP7_75t_R U270 ( .A(n223), .B(n222), .Y(n241) );
  OAI211xp5_ASAP7_75t_R U271 ( .A1(n242), .A2(n241), .B(in_reg[7]), .C(
        w_reg[4]), .Y(n252) );
  HAxp5_ASAP7_75t_R U272 ( .A(n250), .B(n252), .SN(n274) );
  INVxp33_ASAP7_75t_R U273 ( .A(n224), .Y(n225) );
  NOR2xp33_ASAP7_75t_R U274 ( .A(n227), .B(n226), .Y(n234) );
  MAJIxp5_ASAP7_75t_R U275 ( .A(n230), .B(n229), .C(n228), .Y(n233) );
  NOR2xp33_ASAP7_75t_R U276 ( .A(n234), .B(n233), .Y(n236) );
  NAND2xp33_ASAP7_75t_R U277 ( .A(w_reg[5]), .B(in_reg[5]), .Y(n231) );
  HAxp5_ASAP7_75t_R U278 ( .A(n232), .B(n231), .SN(n264) );
  HAxp5_ASAP7_75t_R U279 ( .A(n234), .B(n233), .SN(n265) );
  NOR2xp33_ASAP7_75t_R U280 ( .A(n264), .B(n265), .Y(n235) );
  NOR2xp33_ASAP7_75t_R U281 ( .A(n236), .B(n235), .Y(n244) );
  NAND2xp33_ASAP7_75t_R U282 ( .A(in_reg[6]), .B(w_reg[5]), .Y(n237) );
  HAxp5_ASAP7_75t_R U283 ( .A(n238), .B(n237), .SN(n243) );
  NOR2xp33_ASAP7_75t_R U284 ( .A(n244), .B(n243), .Y(n246) );
  NAND2xp33_ASAP7_75t_R U285 ( .A(in_reg[7]), .B(w_reg[4]), .Y(n240) );
  OAI31xp33_ASAP7_75t_R U286 ( .A1(n242), .A2(n241), .A3(n240), .B(n239), .Y(
        n272) );
  HAxp5_ASAP7_75t_R U287 ( .A(n244), .B(n243), .SN(n271) );
  NOR2xp33_ASAP7_75t_R U288 ( .A(n272), .B(n271), .Y(n245) );
  NOR2xp33_ASAP7_75t_R U289 ( .A(n246), .B(n245), .Y(n273) );
  NAND2xp33_ASAP7_75t_R U290 ( .A(n274), .B(n273), .Y(n299) );
  INVxp33_ASAP7_75t_R U291 ( .A(n247), .Y(n248) );
  NOR2xp33_ASAP7_75t_R U292 ( .A(n249), .B(n248), .Y(n254) );
  INVxp33_ASAP7_75t_R U293 ( .A(n250), .Y(n251) );
  NOR2xp33_ASAP7_75t_R U294 ( .A(n252), .B(n251), .Y(n253) );
  NOR2xp33_ASAP7_75t_R U295 ( .A(n254), .B(n253), .Y(n303) );
  AOI31xp33_ASAP7_75t_R U296 ( .A1(in_reg[7]), .A2(w_reg[7]), .A3(n321), .B(
        n255), .Y(n302) );
  NAND2xp33_ASAP7_75t_R U297 ( .A(w_reg[7]), .B(in_reg[5]), .Y(n257) );
  NAND2xp33_ASAP7_75t_R U298 ( .A(w_reg[5]), .B(in_reg[7]), .Y(n256) );
  MAJIxp5_ASAP7_75t_R U299 ( .A(n307), .B(n257), .C(n256), .Y(n301) );
  HAxp5_ASAP7_75t_R U300 ( .A(n302), .B(n301), .SN(n304) );
  HAxp5_ASAP7_75t_R U301 ( .A(n303), .B(n304), .SN(n298) );
  NOR2xp33_ASAP7_75t_R U302 ( .A(n299), .B(n298), .Y(n300) );
  AND2x2_ASAP7_75t_R U303 ( .A(n259), .B(n258), .Y(n262) );
  NAND2xp33_ASAP7_75t_R U304 ( .A(in_reg[6]), .B(w_reg[4]), .Y(n261) );
  NAND3xp33_ASAP7_75t_R U305 ( .A(n261), .B(w_reg[3]), .C(in_reg[7]), .Y(n260)
         );
  A2O1A1Ixp33_ASAP7_75t_R U306 ( .A1(in_reg[7]), .A2(w_reg[3]), .B(n261), .C(
        n260), .Y(n263) );
  NOR2xp33_ASAP7_75t_R U307 ( .A(n262), .B(n263), .Y(n270) );
  XOR2xp5_ASAP7_75t_R U308 ( .A(n263), .B(n262), .Y(n278) );
  INVxp33_ASAP7_75t_R U309 ( .A(n264), .Y(n267) );
  INVxp33_ASAP7_75t_R U310 ( .A(n265), .Y(n266) );
  HAxp5_ASAP7_75t_R U311 ( .A(n267), .B(n266), .SN(n268) );
  INVxp33_ASAP7_75t_R U312 ( .A(n268), .Y(n277) );
  AND2x2_ASAP7_75t_R U313 ( .A(n278), .B(n277), .Y(n269) );
  NOR2xp33_ASAP7_75t_R U314 ( .A(n270), .B(n269), .Y(n281) );
  HAxp5_ASAP7_75t_R U315 ( .A(n272), .B(n271), .SN(n280) );
  NAND2xp33_ASAP7_75t_R U316 ( .A(n281), .B(n280), .Y(n296) );
  HAxp5_ASAP7_75t_R U317 ( .A(n274), .B(n273), .SN(n295) );
  NOR2xp33_ASAP7_75t_R U318 ( .A(n296), .B(n295), .Y(n297) );
  NAND2xp33_ASAP7_75t_R U319 ( .A(n276), .B(n275), .Y(n288) );
  HAxp5_ASAP7_75t_R U320 ( .A(n278), .B(n277), .SN(n279) );
  INVxp33_ASAP7_75t_R U321 ( .A(n279), .Y(n289) );
  NOR2xp33_ASAP7_75t_R U322 ( .A(n288), .B(n289), .Y(n293) );
  HAxp5_ASAP7_75t_R U323 ( .A(n281), .B(n280), .SN(n282) );
  INVxp33_ASAP7_75t_R U324 ( .A(n282), .Y(n292) );
  AND2x2_ASAP7_75t_R U325 ( .A(n293), .B(n292), .Y(n294) );
  INVxp33_ASAP7_75t_R U326 ( .A(n283), .Y(n287) );
  NOR2xp33_ASAP7_75t_R U327 ( .A(n285), .B(n284), .Y(n286) );
  NOR2xp33_ASAP7_75t_R U328 ( .A(n287), .B(n286), .Y(n327) );
  HAxp5_ASAP7_75t_R U329 ( .A(n289), .B(n288), .SN(n325) );
  NOR2xp33_ASAP7_75t_R U330 ( .A(n327), .B(n325), .Y(n291) );
  NOR2xp33_ASAP7_75t_R U331 ( .A(n325), .B(n326), .Y(n290) );
  NOR2xp33_ASAP7_75t_R U332 ( .A(n291), .B(n290), .Y(n318) );
  HAxp5_ASAP7_75t_R U333 ( .A(n293), .B(n292), .SN(n317) );
  NOR2xp33_ASAP7_75t_R U334 ( .A(n318), .B(n317), .Y(n316) );
  NOR2xp33_ASAP7_75t_R U335 ( .A(n294), .B(n316), .Y(n315) );
  HAxp5_ASAP7_75t_R U336 ( .A(n296), .B(n295), .SN(n314) );
  NOR2xp33_ASAP7_75t_R U337 ( .A(n315), .B(n314), .Y(n313) );
  NOR2xp33_ASAP7_75t_R U338 ( .A(n297), .B(n313), .Y(n312) );
  HAxp5_ASAP7_75t_R U339 ( .A(n299), .B(n298), .SN(n311) );
  NOR2xp33_ASAP7_75t_R U340 ( .A(n312), .B(n311), .Y(n310) );
  NOR2xp33_ASAP7_75t_R U341 ( .A(n300), .B(n310), .Y(n319) );
  NAND2xp33_ASAP7_75t_R U342 ( .A(n302), .B(n301), .Y(n306) );
  OR2x2_ASAP7_75t_R U343 ( .A(n304), .B(n303), .Y(n305) );
  NAND2xp33_ASAP7_75t_R U344 ( .A(n306), .B(n305), .Y(n322) );
  NAND3xp33_ASAP7_75t_R U345 ( .A(in_reg[7]), .B(w_reg[7]), .C(n307), .Y(n308)
         );
  XOR2xp5_ASAP7_75t_R U346 ( .A(n322), .B(n308), .Y(n309) );
  HAxp5_ASAP7_75t_R U347 ( .A(n319), .B(n309), .SN(n178) );
  AO21x1_ASAP7_75t_R U348 ( .A1(n312), .A2(n311), .B(n310), .Y(n177) );
  AO21x1_ASAP7_75t_R U349 ( .A1(n315), .A2(n314), .B(n313), .Y(n176) );
  AO21x1_ASAP7_75t_R U350 ( .A1(n318), .A2(n317), .B(n316), .Y(n175) );
  INVxp33_ASAP7_75t_R U351 ( .A(n319), .Y(n323) );
  AND2x2_ASAP7_75t_R U352 ( .A(w_reg[7]), .B(in_reg[7]), .Y(n320) );
  OAI31xp33_ASAP7_75t_R U353 ( .A1(n323), .A2(n322), .A3(n321), .B(n320), .Y(
        n156) );
  NAND3xp33_ASAP7_75t_R U354 ( .A(n325), .B(n326), .C(n327), .Y(n324) );
  A2O1A1Ixp33_ASAP7_75t_R U355 ( .A1(n327), .A2(n326), .B(n325), .C(n324), .Y(
        n155) );
endmodule

