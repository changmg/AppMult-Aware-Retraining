/////////////////////////////////////////////////////////////
// Created by: Synopsys DC Ultra(TM) in wire load mode
// Version   : O-2018.06-SP1
// Date      : Mon Sep  1 20:53:07 2025
/////////////////////////////////////////////////////////////


module mult_8x8_seq ( clk, in, w, out );
  input [7:0] in;
  input [7:0] w;
  output [15:0] out;
  input clk;
  wire   n154, n155, n156, n157, n158, n159, n160, n161, n162, n163, n164,
         n165, n166, n167, n168, n169, n170, n171, n172, n173, n174, n175,
         \out[3] , \out[0] , n178, n179, n180, n181, n182, n183, n184, n185,
         n186, n187, n188, n189, n190, n191, n192, n193, n194, n195, n196,
         n197, n198, n199, n200, n201, n202, n203, n204, n205, n206, n207,
         n208, n209, n210, n211, n212, n213, n214, n215, n216, n217, n218,
         n219, n220, n221, n222, n223, n224, n225, n226, n227, n228, n229,
         n230, n231, n232, n233, n234, n235, n236, n237, n238, n239, n240,
         n241, n242, n243, n244, n245, n246, n247, n248, n249, n250, n251,
         n252, n253, n254, n255, n256, n257, n258, n259, n260, n261, n262,
         n263, n264, n265, n266, n267, n268, n269, n270, n271, n272, n273,
         n274, n275, n276, n277, n278, n279, n280, n281, n282, n283, n284,
         n285, n286, n287, n288, n289, n290, n291, n292, n293, n294, n295,
         n296, n297, n298, n299, n300, n301, n302, n303, n304, n305, n306,
         n307, n308, n309, n310, n311, n312, n313, n314, n315, n316, n317,
         n318;
  wire   [7:0] in_reg;
  wire   [7:0] w_reg;
  assign out[7] = \out[3] ;
  assign out[6] = \out[3] ;
  assign out[5] = \out[3] ;
  assign out[4] = \out[3] ;
  assign out[3] = \out[3] ;
  assign out[2] = \out[0] ;
  assign out[1] = \out[0] ;
  assign out[0] = \out[0] ;

  DFFHQNx1_ASAP7_75t_R \in_reg_reg[6]  ( .D(n168), .CLK(clk), .QN(in_reg[6])
         );
  DFFHQNx1_ASAP7_75t_R \in_reg_reg[5]  ( .D(n167), .CLK(clk), .QN(in_reg[5])
         );
  DFFHQNx1_ASAP7_75t_R \in_reg_reg[4]  ( .D(n166), .CLK(clk), .QN(in_reg[4])
         );
  DFFHQNx1_ASAP7_75t_R \in_reg_reg[3]  ( .D(n165), .CLK(clk), .QN(in_reg[3])
         );
  DFFHQNx1_ASAP7_75t_R \in_reg_reg[2]  ( .D(n164), .CLK(clk), .QN(in_reg[2])
         );
  DFFHQNx1_ASAP7_75t_R \in_reg_reg[1]  ( .D(n163), .CLK(clk), .QN(in_reg[1])
         );
  DFFHQNx1_ASAP7_75t_R \w_reg_reg[6]  ( .D(n161), .CLK(clk), .QN(w_reg[6]) );
  DFFHQNx1_ASAP7_75t_R \w_reg_reg[4]  ( .D(n159), .CLK(clk), .QN(w_reg[4]) );
  DFFHQNx1_ASAP7_75t_R \w_reg_reg[3]  ( .D(n158), .CLK(clk), .QN(w_reg[3]) );
  DFFHQNx1_ASAP7_75t_R \w_reg_reg[2]  ( .D(n157), .CLK(clk), .QN(w_reg[2]) );
  DFFHQNx1_ASAP7_75t_R \w_reg_reg[1]  ( .D(n156), .CLK(clk), .QN(w_reg[1]) );
  DFFHQNx1_ASAP7_75t_R \out_reg[15]  ( .D(n155), .CLK(clk), .QN(out[15]) );
  DFFHQNx1_ASAP7_75t_R \out_reg[14]  ( .D(n175), .CLK(clk), .QN(out[14]) );
  DFFHQNx1_ASAP7_75t_R \out_reg[13]  ( .D(n174), .CLK(clk), .QN(out[13]) );
  DFFHQNx1_ASAP7_75t_R \out_reg[12]  ( .D(n173), .CLK(clk), .QN(out[12]) );
  DFFHQNx1_ASAP7_75t_R \out_reg[11]  ( .D(n172), .CLK(clk), .QN(out[11]) );
  DFFHQNx1_ASAP7_75t_R \out_reg[10]  ( .D(n171), .CLK(clk), .QN(out[10]) );
  DFFHQNx1_ASAP7_75t_R \out_reg[9]  ( .D(n154), .CLK(clk), .QN(out[9]) );
  DFFHQNx1_ASAP7_75t_R \out_reg[8]  ( .D(n170), .CLK(clk), .QN(out[8]) );
  DFFHQNx1_ASAP7_75t_R \in_reg_reg[7]  ( .D(n169), .CLK(clk), .QN(in_reg[7])
         );
  DFFHQNx1_ASAP7_75t_R \w_reg_reg[7]  ( .D(n162), .CLK(clk), .QN(w_reg[7]) );
  DFFHQNx1_ASAP7_75t_R \w_reg_reg[5]  ( .D(n160), .CLK(clk), .QN(w_reg[5]) );
  TIEHIx1_ASAP7_75t_R U178 ( .H(\out[3] ) );
  TIELOx1_ASAP7_75t_R U179 ( .L(\out[0] ) );
  AOI22xp33_ASAP7_75t_R U180 ( .A1(w_reg[6]), .A2(in_reg[3]), .B1(w_reg[7]), 
        .B2(in_reg[2]), .Y(n220) );
  AOI21xp33_ASAP7_75t_R U181 ( .A1(in_reg[4]), .A2(n213), .B(n216), .Y(n225)
         );
  AOI22xp33_ASAP7_75t_R U182 ( .A1(in_reg[4]), .A2(w_reg[6]), .B1(w_reg[7]), 
        .B2(in_reg[3]), .Y(n216) );
  AOI21xp33_ASAP7_75t_R U183 ( .A1(in_reg[4]), .A2(w_reg[5]), .B(n218), .Y(
        n219) );
  AOI22xp33_ASAP7_75t_R U184 ( .A1(w_reg[6]), .A2(in_reg[2]), .B1(w_reg[7]), 
        .B2(in_reg[1]), .Y(n188) );
  AOI21xp33_ASAP7_75t_R U185 ( .A1(in_reg[2]), .A2(n213), .B(n220), .Y(n217)
         );
  AOI22xp33_ASAP7_75t_R U186 ( .A1(in_reg[4]), .A2(w_reg[7]), .B1(w_reg[6]), 
        .B2(in_reg[5]), .Y(n212) );
  OAI21xp33_ASAP7_75t_R U187 ( .A1(n251), .A2(n210), .B(n209), .Y(n230) );
  AOI21xp33_ASAP7_75t_R U188 ( .A1(in_reg[5]), .A2(w_reg[5]), .B(n214), .Y(
        n215) );
  OAI21xp33_ASAP7_75t_R U189 ( .A1(n236), .A2(n234), .B(n235), .Y(n233) );
  AOI21xp33_ASAP7_75t_R U190 ( .A1(n191), .A2(n190), .B(n189), .Y(n253) );
  AOI21xp33_ASAP7_75t_R U191 ( .A1(in_reg[6]), .A2(w_reg[5]), .B(n230), .Y(
        n211) );
  AOI22xp33_ASAP7_75t_R U192 ( .A1(in_reg[6]), .A2(w_reg[6]), .B1(w_reg[7]), 
        .B2(in_reg[5]), .Y(n206) );
  AOI22xp33_ASAP7_75t_R U193 ( .A1(in_reg[6]), .A2(w_reg[7]), .B1(w_reg[6]), 
        .B2(in_reg[7]), .Y(n249) );
  OAI21xp33_ASAP7_75t_R U194 ( .A1(n205), .A2(n204), .B(n203), .Y(n170) );
  OAI21xp33_ASAP7_75t_R U195 ( .A1(n202), .A2(n201), .B(n313), .Y(n154) );
  INVxp33_ASAP7_75t_R U196 ( .A(w[5]), .Y(n160) );
  INVxp33_ASAP7_75t_R U197 ( .A(w[7]), .Y(n162) );
  INVxp33_ASAP7_75t_R U198 ( .A(in[7]), .Y(n169) );
  INVxp33_ASAP7_75t_R U199 ( .A(w[2]), .Y(n157) );
  INVxp33_ASAP7_75t_R U200 ( .A(w[3]), .Y(n158) );
  INVxp33_ASAP7_75t_R U201 ( .A(w[4]), .Y(n159) );
  INVxp33_ASAP7_75t_R U202 ( .A(w[6]), .Y(n161) );
  INVxp33_ASAP7_75t_R U203 ( .A(in[1]), .Y(n163) );
  INVxp33_ASAP7_75t_R U204 ( .A(in[2]), .Y(n164) );
  INVxp33_ASAP7_75t_R U205 ( .A(in[3]), .Y(n165) );
  INVxp33_ASAP7_75t_R U206 ( .A(in[6]), .Y(n168) );
  INVxp33_ASAP7_75t_R U207 ( .A(w[1]), .Y(n156) );
  INVxp33_ASAP7_75t_R U208 ( .A(in[5]), .Y(n167) );
  INVxp33_ASAP7_75t_R U209 ( .A(in[4]), .Y(n166) );
  NAND2xp33_ASAP7_75t_R U210 ( .A(w_reg[3]), .B(in_reg[6]), .Y(n223) );
  INVxp33_ASAP7_75t_R U211 ( .A(n223), .Y(n236) );
  NAND2xp33_ASAP7_75t_R U212 ( .A(in_reg[5]), .B(w_reg[4]), .Y(n222) );
  NAND2xp33_ASAP7_75t_R U213 ( .A(in_reg[7]), .B(w_reg[2]), .Y(n221) );
  FAx1_ASAP7_75t_R U214 ( .A(n236), .B(n222), .CI(n221), .SN(n269) );
  INVxp33_ASAP7_75t_R U215 ( .A(n269), .Y(n183) );
  NAND3xp33_ASAP7_75t_R U216 ( .A(w_reg[5]), .B(n188), .C(in_reg[3]), .Y(n178)
         );
  A2O1A1Ixp33_ASAP7_75t_R U217 ( .A1(w_reg[5]), .A2(in_reg[3]), .B(n188), .C(
        n178), .Y(n195) );
  NAND2xp33_ASAP7_75t_R U218 ( .A(in_reg[4]), .B(w_reg[4]), .Y(n179) );
  INVxp33_ASAP7_75t_R U219 ( .A(n179), .Y(n182) );
  NAND2xp33_ASAP7_75t_R U220 ( .A(w_reg[3]), .B(in_reg[5]), .Y(n180) );
  NAND2xp33_ASAP7_75t_R U221 ( .A(n180), .B(n179), .Y(n191) );
  INVxp33_ASAP7_75t_R U222 ( .A(n191), .Y(n181) );
  AOI31xp33_ASAP7_75t_R U223 ( .A1(in_reg[5]), .A2(w_reg[3]), .A3(n182), .B(
        n181), .Y(n186) );
  NAND2xp33_ASAP7_75t_R U224 ( .A(in_reg[6]), .B(w_reg[2]), .Y(n185) );
  HAxp5_ASAP7_75t_R U225 ( .A(n186), .B(n185), .SN(n194) );
  NAND2xp33_ASAP7_75t_R U226 ( .A(n195), .B(n194), .Y(n270) );
  HAxp5_ASAP7_75t_R U227 ( .A(n183), .B(n270), .SN(n278) );
  AND3x1_ASAP7_75t_R U228 ( .A(w_reg[6]), .B(w_reg[7]), .C(in_reg[3]), .Y(n213) );
  NAND3xp33_ASAP7_75t_R U229 ( .A(w_reg[5]), .B(n217), .C(in_reg[4]), .Y(n184)
         );
  A2O1A1Ixp33_ASAP7_75t_R U230 ( .A1(w_reg[5]), .A2(in_reg[4]), .B(n217), .C(
        n184), .Y(n252) );
  NAND2xp33_ASAP7_75t_R U231 ( .A(n186), .B(n185), .Y(n190) );
  NAND2xp33_ASAP7_75t_R U232 ( .A(in_reg[3]), .B(w_reg[5]), .Y(n187) );
  NOR2xp33_ASAP7_75t_R U233 ( .A(n188), .B(n187), .Y(n189) );
  INVxp33_ASAP7_75t_R U234 ( .A(n253), .Y(n192) );
  HAxp5_ASAP7_75t_R U235 ( .A(n252), .B(n192), .SN(n277) );
  INVxp33_ASAP7_75t_R U236 ( .A(n277), .Y(n193) );
  HAxp5_ASAP7_75t_R U237 ( .A(n278), .B(n193), .SN(n202) );
  INVxp33_ASAP7_75t_R U238 ( .A(n194), .Y(n196) );
  HAxp5_ASAP7_75t_R U239 ( .A(n196), .B(n195), .SN(n197) );
  NAND3xp33_ASAP7_75t_R U240 ( .A(in_reg[7]), .B(w_reg[1]), .C(n197), .Y(n200)
         );
  INVxp33_ASAP7_75t_R U241 ( .A(n197), .Y(n199) );
  NAND3xp33_ASAP7_75t_R U242 ( .A(n199), .B(in_reg[7]), .C(w_reg[1]), .Y(n198)
         );
  A2O1A1Ixp33_ASAP7_75t_R U243 ( .A1(w_reg[1]), .A2(in_reg[7]), .B(n199), .C(
        n198), .Y(n205) );
  AO222x2_ASAP7_75t_R U244 ( .A1(w_reg[3]), .A2(in_reg[3]), .B1(w_reg[6]), 
        .B2(in_reg[1]), .C1(in_reg[2]), .C2(w_reg[5]), .Y(n204) );
  NAND2xp33_ASAP7_75t_R U245 ( .A(n205), .B(n204), .Y(n203) );
  NAND2xp33_ASAP7_75t_R U246 ( .A(n200), .B(n203), .Y(n201) );
  NAND2xp33_ASAP7_75t_R U247 ( .A(n202), .B(n201), .Y(n313) );
  NAND2xp33_ASAP7_75t_R U248 ( .A(in_reg[6]), .B(w_reg[6]), .Y(n299) );
  INVxp33_ASAP7_75t_R U249 ( .A(n299), .Y(n316) );
  AOI31xp33_ASAP7_75t_R U250 ( .A1(in_reg[5]), .A2(w_reg[7]), .A3(n316), .B(
        n206), .Y(n208) );
  NAND3xp33_ASAP7_75t_R U251 ( .A(in_reg[7]), .B(n208), .C(w_reg[5]), .Y(n207)
         );
  A2O1A1Ixp33_ASAP7_75t_R U252 ( .A1(in_reg[7]), .A2(w_reg[5]), .B(n208), .C(
        n207), .Y(n243) );
  NAND2xp33_ASAP7_75t_R U253 ( .A(w_reg[7]), .B(in_reg[5]), .Y(n251) );
  NAND2xp33_ASAP7_75t_R U254 ( .A(in_reg[4]), .B(w_reg[6]), .Y(n210) );
  INVxp33_ASAP7_75t_R U255 ( .A(n212), .Y(n209) );
  NOR2xp33_ASAP7_75t_R U256 ( .A(n212), .B(n211), .Y(n241) );
  HAxp5_ASAP7_75t_R U257 ( .A(n243), .B(n241), .SN(n244) );
  INVxp33_ASAP7_75t_R U258 ( .A(n225), .Y(n214) );
  NOR2xp33_ASAP7_75t_R U259 ( .A(n216), .B(n215), .Y(n235) );
  OAI211xp5_ASAP7_75t_R U260 ( .A1(n236), .A2(n235), .B(in_reg[7]), .C(
        w_reg[4]), .Y(n246) );
  HAxp5_ASAP7_75t_R U261 ( .A(n244), .B(n246), .SN(n268) );
  INVxp33_ASAP7_75t_R U262 ( .A(n217), .Y(n218) );
  NOR2xp33_ASAP7_75t_R U263 ( .A(n220), .B(n219), .Y(n227) );
  MAJIxp5_ASAP7_75t_R U264 ( .A(n223), .B(n222), .C(n221), .Y(n226) );
  NOR2xp33_ASAP7_75t_R U265 ( .A(n227), .B(n226), .Y(n229) );
  NAND2xp33_ASAP7_75t_R U266 ( .A(in_reg[5]), .B(w_reg[5]), .Y(n224) );
  HAxp5_ASAP7_75t_R U267 ( .A(n225), .B(n224), .SN(n258) );
  HAxp5_ASAP7_75t_R U268 ( .A(n227), .B(n226), .SN(n259) );
  NOR2xp33_ASAP7_75t_R U269 ( .A(n258), .B(n259), .Y(n228) );
  NOR2xp33_ASAP7_75t_R U270 ( .A(n229), .B(n228), .Y(n238) );
  INVxp33_ASAP7_75t_R U271 ( .A(n230), .Y(n232) );
  NAND2xp33_ASAP7_75t_R U272 ( .A(in_reg[6]), .B(w_reg[5]), .Y(n231) );
  HAxp5_ASAP7_75t_R U273 ( .A(n232), .B(n231), .SN(n237) );
  NOR2xp33_ASAP7_75t_R U274 ( .A(n238), .B(n237), .Y(n240) );
  NAND2xp33_ASAP7_75t_R U275 ( .A(in_reg[7]), .B(w_reg[4]), .Y(n234) );
  OAI31xp33_ASAP7_75t_R U276 ( .A1(n236), .A2(n235), .A3(n234), .B(n233), .Y(
        n266) );
  HAxp5_ASAP7_75t_R U277 ( .A(n238), .B(n237), .SN(n265) );
  NOR2xp33_ASAP7_75t_R U278 ( .A(n266), .B(n265), .Y(n239) );
  NOR2xp33_ASAP7_75t_R U279 ( .A(n240), .B(n239), .Y(n267) );
  NAND2xp33_ASAP7_75t_R U280 ( .A(n268), .B(n267), .Y(n291) );
  INVxp33_ASAP7_75t_R U281 ( .A(n241), .Y(n242) );
  NOR2xp33_ASAP7_75t_R U282 ( .A(n243), .B(n242), .Y(n248) );
  INVxp33_ASAP7_75t_R U283 ( .A(n244), .Y(n245) );
  NOR2xp33_ASAP7_75t_R U284 ( .A(n246), .B(n245), .Y(n247) );
  NOR2xp33_ASAP7_75t_R U285 ( .A(n248), .B(n247), .Y(n295) );
  AOI31xp33_ASAP7_75t_R U286 ( .A1(in_reg[7]), .A2(w_reg[7]), .A3(n316), .B(
        n249), .Y(n294) );
  NAND2xp33_ASAP7_75t_R U287 ( .A(w_reg[5]), .B(in_reg[7]), .Y(n250) );
  MAJIxp5_ASAP7_75t_R U288 ( .A(n299), .B(n251), .C(n250), .Y(n293) );
  HAxp5_ASAP7_75t_R U289 ( .A(n294), .B(n293), .SN(n296) );
  HAxp5_ASAP7_75t_R U290 ( .A(n295), .B(n296), .SN(n290) );
  NOR2xp33_ASAP7_75t_R U291 ( .A(n291), .B(n290), .Y(n292) );
  NOR2xp33_ASAP7_75t_R U292 ( .A(n253), .B(n252), .Y(n256) );
  NAND2xp33_ASAP7_75t_R U293 ( .A(in_reg[6]), .B(w_reg[4]), .Y(n255) );
  NAND3xp33_ASAP7_75t_R U294 ( .A(n255), .B(w_reg[3]), .C(in_reg[7]), .Y(n254)
         );
  A2O1A1Ixp33_ASAP7_75t_R U295 ( .A1(in_reg[7]), .A2(w_reg[3]), .B(n255), .C(
        n254), .Y(n257) );
  NOR2xp33_ASAP7_75t_R U296 ( .A(n256), .B(n257), .Y(n264) );
  XOR2xp5_ASAP7_75t_R U297 ( .A(n257), .B(n256), .Y(n272) );
  INVxp33_ASAP7_75t_R U298 ( .A(n258), .Y(n261) );
  INVxp33_ASAP7_75t_R U299 ( .A(n259), .Y(n260) );
  HAxp5_ASAP7_75t_R U300 ( .A(n261), .B(n260), .SN(n262) );
  INVxp33_ASAP7_75t_R U301 ( .A(n262), .Y(n271) );
  AND2x2_ASAP7_75t_R U302 ( .A(n272), .B(n271), .Y(n263) );
  NOR2xp33_ASAP7_75t_R U303 ( .A(n264), .B(n263), .Y(n275) );
  HAxp5_ASAP7_75t_R U304 ( .A(n266), .B(n265), .SN(n274) );
  NAND2xp33_ASAP7_75t_R U305 ( .A(n275), .B(n274), .Y(n288) );
  HAxp5_ASAP7_75t_R U306 ( .A(n268), .B(n267), .SN(n287) );
  NOR2xp33_ASAP7_75t_R U307 ( .A(n288), .B(n287), .Y(n289) );
  OR2x2_ASAP7_75t_R U308 ( .A(n270), .B(n269), .Y(n282) );
  HAxp5_ASAP7_75t_R U309 ( .A(n272), .B(n271), .SN(n273) );
  INVxp33_ASAP7_75t_R U310 ( .A(n273), .Y(n280) );
  NOR2xp33_ASAP7_75t_R U311 ( .A(n282), .B(n280), .Y(n285) );
  HAxp5_ASAP7_75t_R U312 ( .A(n275), .B(n274), .SN(n276) );
  INVxp33_ASAP7_75t_R U313 ( .A(n276), .Y(n284) );
  AND2x2_ASAP7_75t_R U314 ( .A(n285), .B(n284), .Y(n286) );
  NAND2xp33_ASAP7_75t_R U315 ( .A(n278), .B(n277), .Y(n281) );
  NOR2xp33_ASAP7_75t_R U316 ( .A(n280), .B(n281), .Y(n283) );
  NAND3xp33_ASAP7_75t_R U317 ( .A(n282), .B(n280), .C(n281), .Y(n279) );
  A2O1A1Ixp33_ASAP7_75t_R U318 ( .A1(n282), .A2(n281), .B(n280), .C(n279), .Y(
        n312) );
  NOR2xp33_ASAP7_75t_R U319 ( .A(n313), .B(n312), .Y(n311) );
  NOR2xp33_ASAP7_75t_R U320 ( .A(n283), .B(n311), .Y(n310) );
  HAxp5_ASAP7_75t_R U321 ( .A(n285), .B(n284), .SN(n309) );
  NOR2xp33_ASAP7_75t_R U322 ( .A(n310), .B(n309), .Y(n308) );
  NOR2xp33_ASAP7_75t_R U323 ( .A(n286), .B(n308), .Y(n307) );
  HAxp5_ASAP7_75t_R U324 ( .A(n288), .B(n287), .SN(n306) );
  NOR2xp33_ASAP7_75t_R U325 ( .A(n307), .B(n306), .Y(n305) );
  NOR2xp33_ASAP7_75t_R U326 ( .A(n289), .B(n305), .Y(n304) );
  HAxp5_ASAP7_75t_R U327 ( .A(n291), .B(n290), .SN(n303) );
  NOR2xp33_ASAP7_75t_R U328 ( .A(n304), .B(n303), .Y(n302) );
  NOR2xp33_ASAP7_75t_R U329 ( .A(n292), .B(n302), .Y(n314) );
  NAND2xp33_ASAP7_75t_R U330 ( .A(n294), .B(n293), .Y(n298) );
  OR2x2_ASAP7_75t_R U331 ( .A(n296), .B(n295), .Y(n297) );
  NAND2xp33_ASAP7_75t_R U332 ( .A(n298), .B(n297), .Y(n317) );
  NAND3xp33_ASAP7_75t_R U333 ( .A(in_reg[7]), .B(w_reg[7]), .C(n299), .Y(n300)
         );
  XOR2xp5_ASAP7_75t_R U334 ( .A(n317), .B(n300), .Y(n301) );
  HAxp5_ASAP7_75t_R U335 ( .A(n314), .B(n301), .SN(n175) );
  AO21x1_ASAP7_75t_R U336 ( .A1(n304), .A2(n303), .B(n302), .Y(n174) );
  AO21x1_ASAP7_75t_R U337 ( .A1(n307), .A2(n306), .B(n305), .Y(n173) );
  AO21x1_ASAP7_75t_R U338 ( .A1(n310), .A2(n309), .B(n308), .Y(n172) );
  AO21x1_ASAP7_75t_R U339 ( .A1(n313), .A2(n312), .B(n311), .Y(n171) );
  INVxp33_ASAP7_75t_R U340 ( .A(n314), .Y(n318) );
  AND2x2_ASAP7_75t_R U341 ( .A(w_reg[7]), .B(in_reg[7]), .Y(n315) );
  OAI31xp33_ASAP7_75t_R U342 ( .A1(n318), .A2(n317), .A3(n316), .B(n315), .Y(
        n155) );
endmodule

